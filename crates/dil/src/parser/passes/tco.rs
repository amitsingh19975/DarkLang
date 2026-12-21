//! Tail Call Optimization & Self-Tail-Recursion Elimination (`tco`).
//!
//! 1. **Self-Tail-Recursion Elimination (TRE)**: rewrites any `func.func @F` containing
//!    tail-position recursive `func.call @F(...)` -> `func.return` pairs into an O(1)-stack
//!    iterative loop (`cf.br ^tco_loop(...)`), keeping entry-block `llvm.alloca`s hoisted
//!    above the loop header. This eliminates stack growth and unlocks `licm`, `vrp`, and
//!    `purity` inference on tail-recursive functions.
//! 2. **Tail-Call Marking**: tags eligible non-self tail `func.call`s (not passing local
//!    `llvm.alloca` pointers) with `{tail}` for LLVM sibling/tail call optimization.

use dark_lang_common::index::Index as _;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        flags::OpFlags,
        ids::{OpId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::RegionKind,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place},
    rewrite::Matchers,
};

#[derive(Debug, Default)]
pub struct TcoPass {
    /// When `true` (`tco-annotated`), only optimize/mark functions or call sites explicitly
    /// annotated with `{tailcall}`, `{tail}`, or `{musttail}` (keeps unannotated debug/VM
    /// recursion stack frames intact).
    pub annotated_only: bool,
}

impl Pass for TcoPass {
    fn name(&self) -> &'static str {
        if self.annotated_only {
            "tco-annotated"
        } else {
            "tco"
        }
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let funcs: Vec<OpId> = {
            let module = cx.module();
            ops_under(module, target)
                .into_iter()
                .filter(|&op| {
                    let data = module.op(op);
                    data.flags.contains(OpFlags::ISOLATED_FROM_ABOVE)
                        && data.flags.contains(OpFlags::SYMBOL)
                        && data.sym_name.is_valid()
                        && !data.regions.is_empty()
                })
                .collect()
        };

        let mut ed = cx.edit()?;
        let mut eliminated = 0u64;
        let mut marked = 0u64;
        for func in funcs {
            eliminated += eliminate_self_tail_recursion(&mut ed, ctx, func, self.annotated_only);
            marked += mark_tail_calls(&mut ed, ctx, func, self.annotated_only);
        }
        drop(ed);
        cx.stat("self-tail-rec-eliminated", eliminated);
        cx.stat("tail-calls-marked", marked);
        Ok(())
    }
}

/// Returns `true` if `call` (`func.call` or `func.call_indirect`) is immediately followed by
/// `ret` (`func.return`), and `ret` returns `call`'s exact results in order (or both have 0 results).
fn is_tail_call_pair(module: &Module, call: OpId, ret: OpId) -> bool {
    let call_name = module.get_string(module.op(call).name);
    if !matches!(call_name, "func.call" | "func.call_indirect")
        || module.get_string(module.op(ret).name) != "func.return"
    {
        return false;
    }
    if module.op(call).next != ret {
        return false;
    }
    let call_res = &module.op(call).results;
    let ret_ops = &module.op(ret).operands;
    call_res.len() == ret_ops.len()
        && call_res
            .iter()
            .zip(ret_ops.iter())
            .all(|(&(rv, _), u)| rv == u.value)
}

/// Checks if `v` traces back to a local `llvm.alloca` or `memref.alloca` in the current function.
fn derives_from_alloca(module: &Module, ctx: &Context, v: ValueId) -> bool {
    let m = Matchers::new(module, ctx);
    let mut cur = v;
    for _ in 0..8 {
        let Some(def) = m.defining_op(cur) else { return false };
        let name = module.get_string(module.op(def).name);
        if matches!(name, "llvm.alloca" | "memref.alloca") {
            return true;
        }
        if matches!(
            name,
            "llvm.getelementptr"
                | "memref.subview"
                | "memref.cast"
                | "memref.view"
                | "memref.as_ptr"
                | "memref.from_ptr"
        ) && let Some(op0) = module.op(def).operands.first()
        {
            cur = op0.value;
            continue;
        }
        return false;
    }
    false
}

fn callee_sym(module: &Module, ctx: &Context, call: OpId) -> Option<String> {
    match Matchers::new(module, ctx).attr(call, "callee")? {
        AttrValue::SymbolRef(parts, _) if parts.len() == 1 => Some(module.get_ident(parts[0]).to_owned()),
        _ => None,
    }
}

fn eliminate_self_tail_recursion(
    ed: &mut Editor<'_>,
    ctx: &Context,
    func: OpId,
    annotated_only: bool,
) -> u64 {
    let (region, fn_name, entry_blk, entry_args, tail_pairs, split_at) = {
        let module = ed.module();
        let m = Matchers::new(module, ctx);
        if m.attr(func, "notail").is_some() {
            return 0;
        }
        let fn_annotated = m.attr(func, "tailcall").is_some() || m.attr(func, "musttail").is_some();
        let data = module.op(func);
        let Some(&region) = data.regions.first() else { return 0 };
        if !matches!(module.region(region).kind, RegionKind::SsaCfg | RegionKind::Callable) {
            return 0;
        }
        let fn_name = module.get_ident(data.sym_name).to_owned();
        let blocks = &module.region(region).blocks;
        let Some(&entry_blk) = blocks.first() else { return 0 };
        let entry_args: Vec<ValueId> = module.block(entry_blk).args.to_vec();
        let arg_tys: Vec<_> = entry_args.iter().map(|&v| module.value(v).ty).collect();

        // Collect all self-tail-call pairs across top-level blocks of `region`.
        let mut pairs: Vec<(OpId, OpId)> = Vec::new();
        let mut non_entry_alloca = false;
        for (bi, &blk) in blocks.iter().enumerate() {
            let mut seen_non_alloca = false;
            for op in module.block_ops(blk) {
                let oname = module.get_string(module.op(op).name);
                if matches!(oname, "llvm.alloca" | "memref.alloca") {
                    if bi > 0 || seen_non_alloca {
                        non_entry_alloca = true;
                    } else if module
                        .op(op)
                        .operands
                        .iter()
                        .any(|u| entry_args.contains(&u.value))
                    {
                        // Dynamic-sized entry alloca depends on entry args and cannot be hoisted
                        // above the TRE loop header without reusing iteration 0's size.
                        non_entry_alloca = true;
                    }
                } else {
                    seen_non_alloca = true;
                }
            }
            let tail = module.block_tail(blk);
            if !tail.is_valid() || module.get_string(module.op(tail).name) != "func.return" {
                continue;
            }
            let prev = module.op(tail).prev;
            if !prev.is_valid() || !is_tail_call_pair(module, prev, tail) {
                continue;
            }
            if m.attr(prev, "notail").is_some() {
                continue;
            }
            if annotated_only
                && !fn_annotated
                && m.attr(prev, "tail").is_none()
                && m.attr(prev, "musttail").is_none()
            {
                continue;
            }
            if module.get_string(module.op(prev).name) != "func.call"
                || callee_sym(module, ctx, prev).as_deref() != Some(fn_name.as_str())
            {
                continue;
            }
            let call_ops = &module.op(prev).operands;
            if call_ops.len() != arg_tys.len()
                || !call_ops
                    .iter()
                    .zip(&arg_tys)
                    .all(|(u, &ty)| module.value(u.value).ty == ty)
            {
                continue;
            }
            if call_ops.iter().any(|u| derives_from_alloca(module, ctx, u.value)) {
                // Passing an entry-block alloca into a self-tail-call would alias across iterations
                // once the alloca is hoisted above `^tco_loop`.
                non_entry_alloca = true;
                continue;
            }
            pairs.push((prev, tail));
        }

        if pairs.is_empty() || non_entry_alloca {
            return 0;
        }
        // Find first non-alloca op in `entry_blk` (where we split into `^tco_loop`).
        let split_at = module
            .block_ops(entry_blk)
            .find(|&op| !matches!(module.get_string(module.op(op).name), "llvm.alloca" | "memref.alloca"));
        let Some(split_at) = split_at else { return 0 };
        (region, fn_name, entry_blk, entry_args, pairs, split_at)
    };
    let _ = (region, fn_name);

    // Split `entry_blk` at `split_at`: leading allocas stay in `entry_blk`, body moves to `loop_hdr`.
    let loop_hdr = ed.split_block(split_at);
    let mut loop_args: Vec<ValueId> = Vec::with_capacity(entry_args.len());
    for &ea in &entry_args {
        let ty = ed.module().value(ea).ty;
        let la = ed.add_block_arg(loop_hdr, ty);
        loop_args.push(la);
    }
    // Replace all uses of original entry args (which are now in `loop_hdr` or dominated blocks)
    // with `loop_args`, then emit `cf.br ^loop_hdr(%entry_args...)` at end of `entry_blk`.
    // Note: entry-block allocas may use `entry_args` if dynamic; only replace uses NOT in `entry_blk`!
    for (&ea, &la) in entry_args.iter().zip(&loop_args) {
        let sites: Vec<_> = ed.uses().uses_of(ea).to_vec();
        for site in sites {
            if ed.module().op(site.op).parent == entry_blk {
                continue;
            }
            match site.slot {
                crate::parser::pass::UseSlot::Operand(idx) => {
                    ed.set_operand(site.op, idx as usize, la);
                }
                crate::parser::pass::UseSlot::Successor { succ, arg } => {
                    let s = &ed.module().op(site.op).successors[succ as usize];
                    let tgt = s.block;
                    let mut new_args: Vec<ValueId> = s.args.iter().map(|u| u.value).collect();
                    new_args[arg as usize] = la;
                    ed.retarget_successor(site.op, succ as usize, tgt, &new_args);
                }
            }
        }
    }
    ed.create_op_at(
        ctx,
        Place::End(entry_blk),
        "cf.br",
        &[],
        &[],
        &[],
        &[(loop_hdr, entry_args.as_slice())],
    );

    // Replace each `(self_call, ret)` tail pair with `cf.br ^loop_hdr(%call_args...)`.
    let mut count = 0u64;
    for (call, ret) in tail_pairs {
        let call_args: Vec<ValueId> = ed.module().op(call).operands.iter().map(|u| u.value).collect();
        ed.create_op_at(
            ctx,
            Place::Before(call),
            "cf.br",
            &[],
            &[],
            &[],
            &[(loop_hdr, call_args.as_slice())],
        );
        ed.erase_op(ret);
        ed.erase_op(call);
        count += 1;
    }
    count
}

fn mark_tail_calls(
    ed: &mut Editor<'_>,
    ctx: &Context,
    func: OpId,
    annotated_only: bool,
) -> u64 {
    let calls: Vec<(OpId, &'static str)> = {
        let module = ed.module();
        let m = Matchers::new(module, ctx);
        if m.attr(func, "notail").is_some() {
            return 0;
        }
        let fn_must = m.attr(func, "musttail").is_some();
        let fn_hint = fn_must || m.attr(func, "tailcall").is_some();
        let Some(&region) = module.op(func).regions.first() else { return 0 };
        let mut found = Vec::new();
        for &blk in &module.region(region).blocks {
            let tail = module.block_tail(blk);
            if !tail.is_valid() {
                continue;
            }
            let prev = module.op(tail).prev;
            if !prev.is_valid() || !is_tail_call_pair(module, prev, tail) {
                continue;
            }
            if m.attr(prev, "notail").is_some() {
                continue;
            }
            let call_must = m.attr(prev, "musttail").is_some();
            let call_tail = m.attr(prev, "tail").is_some();
            if annotated_only && !fn_hint && !call_must && !call_tail {
                continue;
            }
            let want_must = fn_must || call_must;
            if want_must && call_must {
                continue;
            }
            if !want_must && call_tail {
                continue;
            }
            if module
                .op(prev)
                .operands
                .iter()
                .any(|u| derives_from_alloca(module, ctx, u.value))
            {
                continue;
            }
            found.push((prev, if want_must { "musttail" } else { "tail" }));
        }
        found
    };
    let unit = ctx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    for &(call, attr_name) in &calls {
        ed.set_attr(ctx, call, attr_name, unit);
    }
    calls.len() as u64
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            ir::dumper::Writer,
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run as parse_ir,
        vm::{Value, Vm},
    };

    fn run(src: &str, pipe: &str) -> (String, Value) {
        let mut c = parse_ir(src);
        assert!(!c.has_error, "parse error:\n{}", c.diagnostics);
        let mut reg = PassRegistry::new();
        register_standard(&mut reg);
        let pipeline = Pipeline::parse(pipe, &reg).expect("pipeline");
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        pm.run(&c.ctx, &mut c.module, &consumer, &codes)
            .unwrap_or_else(|_| panic!("failed:\n{}", capture.take()));
        let mut text = String::new();
        Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(&text).expect("vm load");
        let val = vm.call("sum_down", &[Value::Int(100), Value::Int(0)]).expect("vm call");
        (text, val)
    }

    #[test]
    fn tco_eliminates_self_tail_recursion_into_loop() {
        let src = r#"
func.func @sum_down(%n: i64, %acc: i64) -> i64 {
    %z = arith.constant 0 : i64
    %done = arith.cmpi sle, %n, %z : i64
    cf.cond_br %done, ^base, ^rec
^base:
    func.return %acc : i64
^rec:
    %one = arith.constant 1 : i64
    %n1 = arith.subi %n, %one : i64
    %acc1 = arith.addi %acc, %n : i64
    %r = func.call @sum_down(%n1, %acc1) : (i64, i64) -> i64
    func.return %r : i64
}
"#;
        let (out, val) = run(src, "tco, verify-structure, verify-types");
        assert!(!out.contains("func.call @sum_down"), "self-tail call must become loop:\n{out}");
        assert_eq!(val, Value::Int(5050));
    }

    #[test]
    fn tco_does_not_hoist_entry_alloca_passed_to_recursive_call() {
        let src = r#"
func.func @rec_addr(%n: i64, %p: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %slot = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %z = arith.constant 0 : i64
    %done = arith.cmpi sle, %n, %z : i64
    cf.cond_br %done, ^base, ^rec
^base:
    %v = llvm.load %p : !llvm.ptr -> i64
    func.return %v : i64
^rec:
    llvm.store %n, %slot : i64, !llvm.ptr
    %n1 = arith.subi %n, %c1 : i64
    %r = func.call @rec_addr(%n1, %slot) : (i64, !llvm.ptr) -> i64
    func.return %r : i64
}
"#;
        let mut c = parse_ir(src);
        assert!(!c.has_error, "parse error:\n{}", c.diagnostics);
        let mut reg = PassRegistry::new();
        register_standard(&mut reg);
        let pipeline = Pipeline::parse("tco, verify-structure, verify-types", &reg).expect("pipeline");
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        pm.run(&c.ctx, &mut c.module, &consumer, &codes)
            .unwrap_or_else(|_| panic!("failed:\n{}", capture.take()));
        let mut out = String::new();
        Writer::new(&mut out).write_module(&c.ctx, &c.module).expect("prints");
        assert!(
            out.contains("func.call @rec_addr"),
            "must not eliminate self-tail-recursion when entry alloca escapes into call:\n{out}"
        );
    }

    #[test]
    fn tco_handles_indirect_calls_musttail_and_notail() {
        let src = r#"
func.func @dispatch(%f: (i64) -> i64, %x: i64) -> i64 attributes {musttail} {
    %r = func.call_indirect %f(%x) : (i64) -> i64
    func.return %r : i64
}
func.func @no_tco(%n: i64, %acc: i64) -> i64 attributes {notail} {
    %z = arith.constant 0 : i64
    %done = arith.cmpi sle, %n, %z : i64
    cf.cond_br %done, ^base, ^rec
^base:
    func.return %acc : i64
^rec:
    %one = arith.constant 1 : i64
    %n1 = arith.subi %n, %one : i64
    %acc1 = arith.addi %acc, %n : i64
    %r = func.call @no_tco(%n1, %acc1) : (i64, i64) -> i64
    func.return %r : i64
}
"#;
        let mut c = parse_ir(src);
        assert!(!c.has_error, "parse error:\n{}", c.diagnostics);
        let mut reg = PassRegistry::new();
        register_standard(&mut reg);
        let pipeline = Pipeline::parse("tco, verify-structure, verify-types", &reg).expect("pipeline");
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        pm.run(&c.ctx, &mut c.module, &consumer, &codes)
            .unwrap_or_else(|_| panic!("failed:\n{}", capture.take()));
        let mut out = String::new();
        Writer::new(&mut out).write_module(&c.ctx, &c.module).expect("prints");
        assert!(out.contains("func.call_indirect") && out.contains("musttail"), "expected musttail on indirect call:\n{out}");
        assert!(out.contains("func.call @no_tco"), "notail function must not be TRE'd:\n{out}");
    }
}
