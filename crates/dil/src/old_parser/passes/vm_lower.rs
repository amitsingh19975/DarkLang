//! `VmLower` — lower comptime function bodies to the `vm` dialect.
//!
//! Every comptime function is a `#const func.def` (the in-place ones + the
//! `$comptime` clones). This pass walks their bodies and swaps each op the owning
//! dialect knows how to lower (`IrDialect::to_vm`) to its `vm.*` form, **in place**:
//! op-name → `vm.*`, dialect → `vm`, detail → `OpDetail::Vm`, flags → vm flags.
//! Operands / results / type_sig are untouched (the value graph is unchanged), so
//! no RAUW / use-map patching — same discipline as `target-eval`.
//!
//! Ops a dialect doesn't map (`to_vm` → `None`) are left as-is: either comptime-
//! native (interp runs them directly, e.g. `type.const`) or not-yet-lowered. This
//! runs AFTER type inference (some lowerings consult types) and after vm.func
//! cloning. Structural lowerings (scf→cf, coro state-machine) are separate passes.

use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use crate::old_parser::ir::{
    attr::{IrAttrKey, IrAttrValue},
    block::OpDetail,
    context::Context,
    func::FuncFlags,
    ids::OpId,
    loc::TokenSpanIndex,
    module::IrModule,
    operand::IrOperand,
    value::ValueDef,
};
use crate::old_parser::op::ParseContext;
use crate::old_parser::ops::vm::VmOp;
use crate::old_parser::pass::{
    analysis::AnalysisManager, anchor::OpAnchor, context::PassContext, op_ref::OpRefMut,
    pass::Pass, result::PassResult,
};
use crate::old_parser::rewrite::callgraph::{function_ops, top_level_functions};

/// Lower every `#const` (comptime) function's body to `vm.*` where the owning
/// dialect provides a mapping. In-place swap; returns the number of ops lowered.
pub fn lower_to_vm(module: &mut IrModule, ctx: &Context) -> usize {
    // Only comptime functions get a vm body — the in-place `#const` fns and the
    // `$comptime` clones (both carry CONST_EVAL).
    let comptime_fns: Vec<OpId> = top_level_functions(module)
        .into_iter()
        .filter(|(op, _)| {
            module
                .op_func(*op)
                .is_some_and(|fi| fi.flags.contains(FuncFlags::CONST_EVAL))
        })
        .map(|(op, _)| op)
        .collect();

    let mut body_ops: Vec<OpId> = Vec::new();
    for f in comptime_fns {
        body_ops.extend(function_ops(module, f));
    }

    let mut lowered = 0;
    for oid in body_ops {
        // Resolve the vm opcode via the owning dialect's hook (drops the registry
        // guard before the mutation). Keep the original op-name — some lowerings
        // (vm.math) derive an attr from it.
        let (vm, orig_name) = {
            let op = module.op(oid);
            let name = module.get_string(op.op_name).to_owned();
            let registry = ctx.dialects.read();
            let vm = registry
                .lookup(&name, ParseContext::Op)
                .and_then(|d| d.to_vm(op, module, ctx));
            (vm, name)
        };
        if let Some(vm) = vm {
            let new_name = module.intern_string(vm.as_str());
            let o = module.op_mut(oid);
            o.op_name = new_name;
            o.dialect = Some("vm");
            o.detail = OpDetail::Vm(vm);
            o.flags = vm.flags();
            // Stack `vm.alloca` needs a literal (compile-time) size. If the size is
            // a const-defined SSA value, propagate the constant in place so the op
            // carries a literal immediate, not a register read.
            if vm == VmOp::Alloca {
                if let Some(lit) = const_size_literal(module, oid) {
                    module.op_mut(oid).operands[0] = lit;
                }
            }
            // All `math.*` collapse to `vm.math`; carry the function as a `fn` attr
            // (e.g. `math.sin` → `vm.math #{ fn = "sin" }`) since the op-name no
            // longer says which transcendental it is.
            if vm == VmOp::Math {
                let fn_name = orig_name.strip_prefix("math.").unwrap_or(&orig_name);
                set_fn_attr(module, ctx, oid, fn_name);
            }
            lowered += 1;
        }
    }
    lowered
}

/// Set/replace a `fn = "<name>"` string attribute on `oid` (the `vm.math`
/// function selector). Rebuilds the op's attr dict in place.
fn set_fn_attr(module: &mut IrModule, ctx: &Context, oid: OpId, fn_name: &str) {
    let fn_key = module.intern_ident("fn");
    let val = IrAttrValue::Str(module.intern_string(fn_name), TokenSpanIndex::INVALID);
    let old = module.op(oid).attrs;
    let mut entries: Vec<(IrAttrKey, IrAttrValue)> =
        ctx.get_attr(old).map(|d| d.to_vec()).unwrap_or_default();
    let mut found = false;
    for (k, v) in entries.iter_mut() {
        if let IrAttrKey::Ident(id, _) = k {
            if *id == fn_key {
                *v = val.clone();
                found = true;
                break;
            }
        }
    }
    if !found {
        entries.push((IrAttrKey::Ident(fn_key, TokenSpanIndex::INVALID), val));
    }
    let new_attrs = ctx.intern_attr(entries.into_boxed_slice());
    module.op_mut(oid).attrs = new_attrs;
}

/// If op's first operand is an SSA value defined by a `const` op, return that
/// constant's literal operand (to propagate as a `vm.alloca` size immediate).
fn const_size_literal(module: &IrModule, oid: OpId) -> Option<IrOperand> {
    let IrOperand::Ssa(v) = *module.op(oid).operands.first()? else {
        return None;
    };
    let ValueDef::OpResult { op: def, .. } = module.value(v).def else {
        return None;
    };
    if !matches!(
        module.get_string(module.op(def).op_name),
        "arith.const" | "vm.const"
    ) {
        return None;
    }
    match module.op(def).operands.first() {
        Some(lit @ IrOperand::IntLit { .. }) => Some(lit.clone()),
        _ => None,
    }
}

/// Pass wrapper.
pub struct VmLowerPass;

impl Pass for VmLowerPass {
    fn name(&self) -> &'static str {
        "vm-lower"
    }

    fn anchor(&self) -> OpAnchor {
        OpAnchor::Module
    }

    fn run(
        &mut self,
        mut op: OpRefMut<'_>,
        _am: &mut AnalysisManager,
        ctx: &mut PassContext,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> PassResult {
        let ir_ctx = ctx.ir_ctx.clone();
        lower_to_vm(op.module_mut(), &ir_ctx);
        PassResult::Success
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::old_parser::rewrite::clone_comptime_functions;
    use crate::testing::compile;

    fn op_names_in(module: &IrModule, func_op: OpId) -> Vec<String> {
        function_ops(module, func_op)
            .into_iter()
            .map(|o| module.get_string(module.op(o).op_name).to_string())
            .collect()
    }

    fn func_named(module: &IrModule, name: &str) -> Option<OpId> {
        top_level_functions(module)
            .into_iter()
            .find(|(_, n)| module.get_ident(*n) == name)
            .map(|(op, _)| op)
    }

    #[test]
    fn lowers_const_fn_arith_to_vm() {
        let mut r = compile(
            r#"
            #const func.def @c(%a : !i32, %b : !i32) -> !i32 {
                ^entry:
                    %s = arith.addi %a, %b : !i32;
                    %d = arith.muli %s, %a : !i32;
                    ctrl.ret %d : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        let n = lower_to_vm(&mut r.module, &ctx);
        assert!(n >= 2, "lowered arith ops, got {n}");

        let c = func_named(&r.module, "c").unwrap();
        let names = op_names_in(&r.module, c);
        assert!(names.contains(&"vm.addi".to_string()), "got {names:?}");
        assert!(names.contains(&"vm.muli".to_string()), "got {names:?}");
        // ctrl.ret lowers to vm.ret (ctrl dialect mapping).
        assert!(names.contains(&"vm.ret".to_string()), "got {names:?}");
    }

    #[test]
    fn lowers_own_ops_to_vm() {
        let mut r = compile(
            r#"
            #const func.def @c() {
                ^entry:
                    %p = own.alloca 64 : !i32 -> !ptr(!i32);
                    own.drop %p;
                    ctrl.ret;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        lower_to_vm(&mut r.module, &ctx);
        let c = func_named(&r.module, "c").unwrap();
        let names = op_names_in(&r.module, c);
        // Literal size 64 → statically known → stack alloc.
        assert!(
            names.contains(&"vm.alloca".to_string()),
            "own.alloca(const) → vm.alloca: {names:?}"
        );
        assert!(
            names.contains(&"vm.drop".to_string()),
            "own.drop → vm.drop: {names:?}"
        );
    }

    #[test]
    fn alloca_const_size_propagated_as_literal() {
        // Size is a const-defined SSA (%n = arith.const 32) → vm.alloca, and the
        // constant is propagated so the size operand is a literal immediate.
        let mut r = compile(
            r#"
            #const func.def @c() {
                ^entry:
                    %n = arith.const 32 : !i32;
                    %p = own.alloca %n : !i32 -> !ptr(!i32);
                    own.drop %p;
                    ctrl.ret;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        lower_to_vm(&mut r.module, &ctx);
        let c = func_named(&r.module, "c").unwrap();
        let alloca = function_ops(&r.module, c)
            .into_iter()
            .find(|&o| r.module.get_string(r.module.op(o).op_name) == "vm.alloca")
            .expect("own.alloca(const SSA) → vm.alloca");
        assert!(
            matches!(
                r.module.op(alloca).operands.first(),
                Some(super::IrOperand::IntLit { .. })
            ),
            "const size propagated to a literal immediate"
        );
    }

    #[test]
    fn lowers_math_to_vm_math_with_fn_attr() {
        let mut r = compile(
            r#"
            #const func.def @m(%x : !f64) -> !f64 {
                ^entry:
                    %s = math.sin %x : !f64;
                    ctrl.ret %s : !f64;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        lower_to_vm(&mut r.module, &ctx);
        let m = func_named(&r.module, "m").unwrap();
        let math_op = function_ops(&r.module, m)
            .into_iter()
            .find(|&o| r.module.get_string(r.module.op(o).op_name) == "vm.math")
            .expect("math.sin → vm.math");
        // The function selector is carried as a `fn = "sin"` attr.
        let attrs = r.ctx.get_attr(r.module.op(math_op).attrs).expect("fn attr");
        let fn_key = r.module.intern_ident("fn");
        let has_sin = attrs.iter().any(|(k, v)| {
            matches!((k, v),
                (IrAttrKey::Ident(id, _), IrAttrValue::Str(s, _))
                    if *id == fn_key && r.module.get_string(*s) == "sin")
        });
        assert!(has_sin, "vm.math carries fn=\"sin\"");
    }

    #[test]
    fn runtime_fn_not_lowered() {
        // A non-#const fn keeps arith (binary path) — only comptime bodies become vm.
        let mut r = compile(
            r#"
            func.def @rt(%a : !i32, %b : !i32) -> !i32 {
                ^entry:
                    %s = arith.addi %a, %b : !i32;
                    ctrl.ret %s : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        lower_to_vm(&mut r.module, &ctx);
        let rt = func_named(&r.module, "rt").unwrap();
        let names = op_names_in(&r.module, rt);
        assert!(
            names.contains(&"arith.addi".to_string()),
            "runtime stays arith: {names:?}"
        );
    }

    #[test]
    fn lowers_cloned_comptime_body() {
        // The `$comptime` clone of a coexisting fn is CONST_EVAL → its body lowers.
        let mut r = compile(
            r#"
            #const func.def @ct() -> !i32 {
                ^entry:
                    %v = func.call @shared() : () -> !i32;
                    ctrl.ret %v : !i32;
            }
            func.def @shared() -> !i32 {
                ^entry:
                    %one = arith.const 1 : !i32;
                    %r = arith.addi %one, %one : !i32;
                    ctrl.ret %r : !i32;
            }
            func.def @rt() -> !i32 {
                ^entry:
                    %v = func.call @shared() : () -> !i32;
                    ctrl.ret %v : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        clone_comptime_functions(&mut r.module, &ctx);
        lower_to_vm(&mut r.module, &ctx);

        // @shared$comptime (clone) lowered; runtime @shared stays arith.
        let clone = func_named(&r.module, "shared$comptime").expect("clone present");
        let clone_names = op_names_in(&r.module, clone);
        assert!(
            clone_names.contains(&"vm.addi".to_string()),
            "clone lowered: {clone_names:?}"
        );
        assert!(
            clone_names.contains(&"vm.const".to_string()),
            "clone lowered: {clone_names:?}"
        );
        assert!(
            clone_names.contains(&"vm.ret".to_string()),
            "ctrl lowered: {clone_names:?}"
        );

        // @ct is #const → lowered in place (not cloned); its call to
        // @shared$comptime lowers to vm.call.
        let ct = func_named(&r.module, "ct").expect("@ct in place");
        assert!(
            op_names_in(&r.module, ct).contains(&"vm.call".to_string()),
            "func.call lowered to vm.call"
        );

        let shared = func_named(&r.module, "shared").unwrap();
        let shared_names = op_names_in(&r.module, shared);
        assert!(
            shared_names.contains(&"arith.addi".to_string()),
            "runtime stays arith: {shared_names:?}"
        );
    }
}
