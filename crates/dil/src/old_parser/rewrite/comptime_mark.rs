//! Comptime marking — which top-level functions need a `vm.func` clone.
//!
//! The forward dual of dead-function elimination: that walks the call graph
//! *backward* from runtime roots to find what to keep; this walks *forward* from
//! comptime seeds to find what must also exist at compile time.
//!
//! Seeds:
//!   * `#const func.def` — the whole function is comptime (`FuncFlags::CONST_EVAL`).
//!   * a function returning `!type` — it computes a compile-time type, so it must
//!     run at comptime.
//!   * the **callee** of any `#const` call op (`op.is_const` + `IS_CALL`).
//!   * the **argument producer** of a `#const` *or* `!type` param — that value is
//!     forced compile-time, so the computation behind it (backward slice) runs at
//!     comptime. (`!type` is always compile-time; a runtime type is the explicit
//!     `!ptr<!TypeInfo>`.) The consuming function itself stays runtime —
//!     monomorphized per type/value.
//!
//! Propagation: a marked function pulls in every function it references — those
//! run at comptime too. Iterate to fixpoint.
//!
//! Output: the set of `func.def` op ids needing a `vm.func` specialization. The
//! generator (later) clones each into the `@comptime` module, lowering its body
//! `arith.*`/`ctrl.*` → `vm.*`.

use ahash::{AHashMap, AHashSet};

use crate::old_parser::ir::context::Context;
use crate::old_parser::ir::func::FuncFlags;
use crate::old_parser::ir::types::IrType;
use crate::old_parser::ir::value::ValueDef;
use crate::old_parser::ir::{
    ids::{OpId, TypeId, ValueId},
    module::IrModule,
    operand::IrOperand,
};
use crate::old_parser::op::{CallInterface, CallTarget, OpFlags};
use crate::old_parser::pass::use_def::for_each_ssa_use;
use dark_lang_common::value_store::IdentifierId;

use super::callgraph::{collect_global_refs, function_ops, function_refs, top_level_functions};

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::ComptimeNotEvaluable;
use dark_lang_features::cpu::CpuArch;

/// Is `op` a `#const func.def` (whole-function comptime)?
fn is_const_eval_func(module: &IrModule, op: OpId) -> bool {
    module
        .op_func(op)
        .is_some_and(|fi| fi.flags.contains(FuncFlags::CONST_EVAL))
}

/// Is `tid` the `!type` type — a compile-time type value?
fn is_type_val(ctx: &Context, tid: TypeId) -> bool {
    matches!(ctx.get_type(tid), Some(IrType::TypeVal))
}

/// Mark every function reached in the backward dataflow slice of `start` — the
/// computation that produces a value forced constant by a `#const` param. Any
/// op in the slice that names a symbol (`@callee`, `func.ref @g`) pulls that
/// function into comptime; the walk continues through SSA operands so nested
/// producers are caught.
fn mark_backward_slice(
    module: &IrModule,
    funcs: &AHashMap<IdentifierId, OpId>,
    start: ValueId,
    marked: &mut AHashSet<OpId>,
    work: &mut Vec<OpId>,
    visited: &mut AHashSet<ValueId>,
) {
    let mut stack = vec![start];
    while let Some(v) = stack.pop() {
        if !visited.insert(v) {
            continue;
        }
        let ValueDef::OpResult { op, .. } = module.value(v).def else {
            continue; // param / block-arg / undefined — slice ends here
        };
        // Symbols named by this producing op become comptime.
        let mut refs = AHashSet::new();
        for operand in &module.op(op).operands {
            collect_global_refs(operand, &mut refs);
        }
        for name in refs {
            if let Some(&f) = funcs.get(&name) {
                if marked.insert(f) {
                    work.push(f);
                }
            }
        }
        // Continue backward through the op's SSA inputs.
        for operand in &module.op(op).operands {
            for_each_ssa_use(operand, &mut |u| stack.push(u));
        }
    }
}

/// Top-level functions that need a comptime (`vm.func`) clone.
pub fn mark_comptime_functions(module: &IrModule, ctx: &Context) -> AHashSet<OpId> {
    let funcs: AHashMap<_, OpId> = top_level_functions(module)
        .into_iter()
        .map(|(op, name)| (name, op))
        .collect();

    let mut marked: AHashSet<OpId> = AHashSet::new();
    let mut work: Vec<OpId> = Vec::new();

    // Seed 1: explicitly `#const` functions, and functions that RETURN a `!type`
    // (they compute a compile-time type → must run at comptime).
    for (&_name, &op) in &funcs {
        let returns_type = module
            .op_func(op)
            .is_some_and(|fi| fi.ret_ty.iter().any(|&t| is_type_val(ctx, t)));
        if (is_const_eval_func(module, op) || returns_type) && marked.insert(op) {
            work.push(op);
        }
    }

    // Seed 2: callees of `#const` call ops, wherever they appear.
    for (_, op) in module.ops.iter() {
        if op.is_const && op.flags.contains(OpFlags::IS_CALL) {
            let mut refs = AHashSet::new();
            for operand in &op.operands {
                collect_global_refs(operand, &mut refs);
            }
            for name in refs {
                if let Some(&callee) = funcs.get(&name) {
                    if marked.insert(callee) {
                        work.push(callee);
                    }
                }
            }
        }
    }

    // Seed 3: a `#const` param forces its argument constant, so the argument's
    // producing computation must run at comptime. For each call whose callee has
    // a `#const` param, backward-slice the matching argument and mark the
    // functions that produce it.
    let mut visited: AHashSet<ValueId> = AHashSet::new();
    for (_, call) in module.ops.iter() {
        if !call.flags.contains(OpFlags::IS_CALL) {
            continue;
        }
        let Some(ci) = CallInterface::from_generic(call) else {
            continue;
        };
        let CallTarget::Direct(name) = ci.callee else {
            continue;
        };
        let Some(&callee_op) = funcs.get(&name) else {
            continue;
        };
        let Some(fi) = module.op_func(callee_op) else {
            continue;
        };
        for (i, p) in fi.params.iter().enumerate() {
            // A `#const` param or a `!type` param forces its argument constant —
            // a `!type` value is compile-time by definition.
            if !(p.is_const || is_type_val(ctx, p.ty)) {
                continue;
            }
            let Some(&arg_idx) = ci.arg_operands.get(i) else {
                continue;
            };
            if let Some(IrOperand::Ssa(v)) = call.operands.get(arg_idx) {
                mark_backward_slice(module, &funcs, *v, &mut marked, &mut work, &mut visited);
            }
        }
    }

    // Forward closure: a comptime function's callees are comptime too.
    while let Some(f) = work.pop() {
        for name in function_refs(module, f) {
            if let Some(&g) = funcs.get(&name) {
                if marked.insert(g) {
                    work.push(g);
                }
            }
        }
    }

    marked
}

/// Collect the ops in `start`'s backward dataflow slice (the producers of a
/// value forced constant). Mirrors [`mark_backward_slice`] but records the *ops*
/// rather than the functions they name.
fn collect_slice_ops(
    module: &IrModule,
    start: ValueId,
    ops: &mut AHashSet<OpId>,
    visited: &mut AHashSet<ValueId>,
) {
    let mut stack = vec![start];
    while let Some(v) = stack.pop() {
        if !visited.insert(v) {
            continue;
        }
        let ValueDef::OpResult { op, .. } = module.value(v).def else {
            continue;
        };
        ops.insert(op);
        for operand in &module.op(op).operands {
            for_each_ssa_use(operand, &mut |u| stack.push(u));
        }
    }
}

/// Ops the compiler evaluates at compile time: every `#const` op, plus the
/// backward-slice ops that produce a value forced constant by a `#const` / `!type`
/// param. Their outgoing call/ref edges are **comptime** edges — so a function
/// reached only through them needs no runtime version. Used by vm.func cloning to
/// decide coexistence (clone) vs comptime-only (lower in place).
pub(crate) fn comptime_executed_ops(module: &IrModule, ctx: &Context) -> AHashSet<OpId> {
    let funcs: AHashMap<_, OpId> = top_level_functions(module)
        .into_iter()
        .map(|(op, name)| (name, op))
        .collect();

    let mut ops = AHashSet::new();
    // Every `#const` op (includes `#const` calls).
    for (id, op) in module.ops.iter() {
        if op.is_const {
            ops.insert(id);
        }
    }

    // Producer slices: a `#const` / `!type` param forces its argument constant.
    let mut visited: AHashSet<ValueId> = AHashSet::new();
    for (_, call) in module.ops.iter() {
        if !call.flags.contains(OpFlags::IS_CALL) {
            continue;
        }
        let Some(ci) = CallInterface::from_generic(call) else {
            continue;
        };
        let CallTarget::Direct(name) = ci.callee else {
            continue;
        };
        let Some(&callee_op) = funcs.get(&name) else {
            continue;
        };
        let Some(fi) = module.op_func(callee_op) else {
            continue;
        };
        for (i, p) in fi.params.iter().enumerate() {
            if !(p.is_const || is_type_val(ctx, p.ty)) {
                continue;
            }
            let Some(&arg_idx) = ci.arg_operands.get(i) else {
                continue;
            };
            if let Some(IrOperand::Ssa(v)) = call.operands.get(arg_idx) {
                collect_slice_ops(module, *v, &mut ops, &mut visited);
            }
        }
    }
    ops
}

/// Why a function required at comptime can't be evaluated. Extend as more
/// blockers are recognised (runtime side effects, unresolvable externs, …).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComptimeBlocker {
    /// `func.call_indirect` through a pointer whose target can't be determined
    /// (it arrives as a function param / block arg — opaque within this body).
    OpaqueIndirectCall,
    /// An arch/asm op for `target` that the compile `host` can't execute (cross
    /// compilation): the comptime interpreter runs on the host, so only
    /// host-arch asm could be JITed. The decision is purely triplet-relative.
    CrossArchAsm { target: CpuArch, host: CpuArch },
}

impl ComptimeBlocker {
    pub fn reason(self) -> String {
        match self {
            ComptimeBlocker::OpaqueIndirectCall => {
                "indirect call through a function pointer whose target cannot be determined".into()
            }
            ComptimeBlocker::CrossArchAsm { target, host } => format!(
                "contains `{target}` assembly, which cannot run on the compile host (`{host}`)"
            ),
        }
    }
}

/// A concrete reason a comptime-required function can't be evaluated.
#[derive(Debug, Clone, Copy)]
pub struct ComptimeBlock {
    /// The top-level function op required at comptime.
    pub func: OpId,
    /// The offending op inside it.
    pub op: OpId,
    pub blocker: ComptimeBlocker,
}

/// Does `fptr`'s value arrive from a source we can't reason about within this
/// function (a param / block arg / undefined)? Op-produced pointers (`func.ref`,
/// loads, selects) are treated as potentially resolvable for now.
fn is_opaque_fptr(module: &IrModule, fptr: ValueId) -> bool {
    matches!(
        module.value(fptr).def,
        ValueDef::FuncParam { .. } | ValueDef::BlockArg { .. } | ValueDef::Undefined
    )
}

/// Scan each comptime-required function for ops that can't run at compile time,
/// returning a blocker per offending op. `host` is the arch the comptime
/// interpreter runs on (cross-compilation makes target asm unrunnable). Pure
/// analysis — emission is separate.
pub fn find_comptime_blockers(
    module: &IrModule,
    marked: &AHashSet<OpId>,
    host: CpuArch,
) -> Vec<ComptimeBlock> {
    let mut blocks = Vec::new();
    for &func in marked {
        for op_id in function_ops(module, func) {
            let op = module.op(op_id);

            // Arch/asm op for a non-host arch — can't run on the host.
            if let Some(target) = op.dialect.and_then(CpuArch::from_str) {
                if target != host {
                    blocks.push(ComptimeBlock {
                        func,
                        op: op_id,
                        blocker: ComptimeBlocker::CrossArchAsm { target, host },
                    });
                    continue;
                }
            }

            // Indirect call through an unknowable function pointer.
            if op.flags.contains(OpFlags::IS_CALL) {
                if let Some(ci) = CallInterface::from_generic(op) {
                    if let CallTarget::Indirect(fptr) = ci.callee {
                        if is_opaque_fptr(module, fptr) {
                            blocks.push(ComptimeBlock {
                                func,
                                op: op_id,
                                blocker: ComptimeBlocker::OpaqueIndirectCall,
                            });
                        }
                    }
                }
            }
        }
    }
    blocks
}

/// Emit an E074 per blocker (primary marker on the offending op, message naming
/// the function + the reason). Returns the count emitted.
pub fn emit_comptime_blockers(
    module: &IrModule,
    blocks: &[ComptimeBlock],
    emitter: &Emitter<'_, TokenIndex>,
) -> usize {
    for b in blocks {
        let fname = module.get_ident(module.op(b.func).sym_name);
        let span = module.get_token_span(module.op(b.op).src_token);
        emitter
            .error(
                span.start_index(),
                ComptimeNotEvaluable::message(fname, &b.blocker.reason()),
            )
            .code(ComptimeNotEvaluable::CODE)
            .emit()
            .ok();
    }
    blocks.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::compile;

    fn marked_names(module: &IrModule, marked: &AHashSet<OpId>) -> Vec<String> {
        let mut v: Vec<String> = marked
            .iter()
            .map(|&op| module.get_ident(module.op(op).sym_name).to_string())
            .collect();
        v.sort();
        v
    }

    #[test]
    fn const_func_and_its_callees_marked() {
        let mut r = compile(
            r#"
            #const func.def @c() -> !i32 {
                ^entry:
                    %v = func.call @helper() : () -> !i32;
                    ctrl.ret %v : !i32;
            }
            func.def @helper() -> !i32 {
                ^entry:
                    %x = arith.const 1 : !i32;
                    ctrl.ret %x : !i32;
            }
            func.def @runtime() -> !i32 {
                ^entry:
                    %x = arith.const 2 : !i32;
                    ctrl.ret %x : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let marked = mark_comptime_functions(&r.module, &r.ctx);
        assert_eq!(marked_names(&r.module, &marked), vec!["c", "helper"]);
    }

    #[test]
    fn comptime_closure_is_transitive() {
        // #const @root → @a → @b all comptime; @unrelated untouched.
        let mut r = compile(
            r#"
            #const func.def @root() -> !i32 {
                ^entry:
                    %v = func.call @a() : () -> !i32;
                    ctrl.ret %v : !i32;
            }
            func.def @a() -> !i32 {
                ^entry:
                    %v = func.call @b() : () -> !i32;
                    ctrl.ret %v : !i32;
            }
            func.def @b() -> !i32 {
                ^entry:
                    %x = arith.const 9 : !i32;
                    ctrl.ret %x : !i32;
            }
            func.def @unrelated() -> !i32 {
                ^entry:
                    %x = arith.const 2 : !i32;
                    ctrl.ret %x : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let marked = mark_comptime_functions(&r.module, &r.ctx);
        assert_eq!(marked_names(&r.module, &marked), vec!["a", "b", "root"]);
    }

    #[test]
    fn indirect_call_via_func_ref_is_tracked() {
        // `func.ref @g` embeds `@g` as a Global operand, so an indirect call
        // through it is already a comptime edge — no points-to needed for the
        // address-taken-by-name case.
        let mut r = compile(
            r#"
            #const func.def @root() -> !i32 {
                ^entry:
                    %f = func.ref @g : !fn();
                    %v = func.call_indirect %f : (!fn()) -> !i32;
                    ctrl.ret %v : !i32;
            }
            func.def @g() -> !i32 {
                ^entry:
                    %x = arith.const 1 : !i32;
                    ctrl.ret %x : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let marked = mark_comptime_functions(&r.module, &r.ctx);
        assert_eq!(marked_names(&r.module, &marked), vec!["g", "root"]);
    }

    #[test]
    fn const_param_marks_argument_producer() {
        // @needs_const has a #const param. At the call site its argument %v is
        // produced by @producer → @producer must run at comptime. @needs_const
        // itself stays runtime (it just receives a baked-in constant).
        let mut r = compile(
            r#"
            func.def @needs_const(#const %n : !i32) -> !i32 {
                ^entry:
                    ctrl.ret %n : !i32;
            }
            func.def @producer() -> !i32 {
                ^entry:
                    %x = arith.const 5 : !i32;
                    ctrl.ret %x : !i32;
            }
            func.def @caller() -> !i32 {
                ^entry:
                    %v = func.call @producer() : () -> !i32;
                    %r = func.call @needs_const(%v) : (!i32) -> !i32;
                    ctrl.ret %r : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let marked = mark_comptime_functions(&r.module, &r.ctx);
        assert_eq!(marked_names(&r.module, &marked), vec!["producer"]);
    }

    #[test]
    fn opaque_indirect_call_is_a_blocker() {
        // @bad is #const (required comptime) but calls through a function-pointer
        // PARAM — target unknowable → E074 blocker.
        let mut r = compile(
            r#"
            #const func.def @bad(%f : !fn()) -> !i32 {
                ^entry:
                    %v = func.call_indirect %f : (!fn()) -> !i32;
                    ctrl.ret %v : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let marked = mark_comptime_functions(&r.module, &r.ctx);
        let blocks = find_comptime_blockers(&r.module, &marked, CpuArch::current());
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].blocker, ComptimeBlocker::OpaqueIndirectCall);
    }

    #[test]
    fn resolvable_indirect_call_is_not_a_blocker() {
        // Same shape but the pointer is a `func.ref @g` — resolvable, no blocker.
        let mut r = compile(
            r#"
            #const func.def @ok() -> !i32 {
                ^entry:
                    %f = func.ref @g : !fn();
                    %v = func.call_indirect %f : (!fn()) -> !i32;
                    ctrl.ret %v : !i32;
            }
            func.def @g() -> !i32 {
                ^entry:
                    %x = arith.const 1 : !i32;
                    ctrl.ret %x : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let marked = mark_comptime_functions(&r.module, &r.ctx);
        let blocks = find_comptime_blockers(&r.module, &marked, CpuArch::current());
        assert!(blocks.is_empty());
    }

    #[test]
    fn type_returning_func_is_comptime() {
        // @compute_type computes a `!type` → must run at comptime; its callee
        // @helper too. @plain (no !type) untouched.
        let mut r = compile(
            r#"
            func.def @compute_type(%seed : !type) -> !type {
                ^entry:
                    %t = func.call @helper(%seed) : (!type) -> !type;
                    ctrl.ret %t : !type;
            }
            func.def @helper(%u : !type) -> !type {
                ^entry:
                    ctrl.ret %u : !type;
            }
            func.def @plain() -> !i32 {
                ^entry:
                    %x = arith.const 1 : !i32;
                    ctrl.ret %x : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let marked = mark_comptime_functions(&r.module, &r.ctx);
        assert_eq!(
            marked_names(&r.module, &marked),
            vec!["compute_type", "helper"]
        );
    }

    #[test]
    fn type_param_marks_argument_producer() {
        // @takes_type has a `!type` param. Its argument %t is produced by
        // @make_type → @make_type runs at comptime. @takes_type stays runtime.
        let mut r = compile(
            r#"
            func.def @takes_type(%T : !type, %x : !i32) -> !i32 {
                ^entry:
                    ctrl.ret %x : !i32;
            }
            func.def @make_type(%seed : !type) -> !type {
                ^entry:
                    ctrl.ret %seed : !type;
            }
            func.def @caller(%s : !type, %x : !i32) -> !i32 {
                ^entry:
                    %t = func.call @make_type(%s) : (!type) -> !type;
                    %r = func.call @takes_type(%t, %x) : (!type, !i32) -> !i32;
                    ctrl.ret %r : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let marked = mark_comptime_functions(&r.module, &r.ctx);
        // @make_type marked (returns !type AND is the producer); @takes_type not.
        assert!(marked_names(&r.module, &marked).contains(&"make_type".to_string()));
        assert!(!marked_names(&r.module, &marked).contains(&"takes_type".to_string()));
    }

    #[test]
    fn cross_arch_asm_is_a_blocker() {
        // #const @asm_fn contains arm64 assembly. Compiling for a non-arm64 host
        // → the comptime interpreter can't run it → blocker. Same host → none.
        let mut r = compile(
            r#"
            #const func.def @asm_fn() {
                ^entry:
                    arm64.add x0, x0, x1 : !i64;
                    ctrl.ret;
            }
            "#,
        )
        .expect("parse ok");
        let marked = mark_comptime_functions(&r.module, &r.ctx);

        // Host is x86_64 → arm64 asm can't run.
        let cross = find_comptime_blockers(&r.module, &marked, CpuArch::X86_64);
        assert_eq!(cross.len(), 1);
        assert_eq!(
            cross[0].blocker,
            ComptimeBlocker::CrossArchAsm {
                target: CpuArch::AArch64,
                host: CpuArch::X86_64,
            }
        );

        // Host is arm64 → same arch, runnable, no blocker.
        let same = find_comptime_blockers(&r.module, &marked, CpuArch::AArch64);
        assert!(same.is_empty());
    }

    #[test]
    fn no_const_means_nothing_marked() {
        let mut r = compile(
            r#"
            func.def @a() -> !i32 {
                ^entry:
                    %v = func.call @b() : () -> !i32;
                    ctrl.ret %v : !i32;
            }
            func.def @b() -> !i32 {
                ^entry:
                    %x = arith.const 1 : !i32;
                    ctrl.ret %x : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let marked = mark_comptime_functions(&r.module, &r.ctx);
        assert!(marked.is_empty());
    }
}
