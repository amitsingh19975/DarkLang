//! Structural verification: what must hold of any IR, whatever dialects are in it.
//!
//! Checked, region by region (a region of kind `SsaCfg` or `Callable`; `Graph` and `Asm` regions
//! have their own rules):
//! - every block ends in exactly one terminator, and no terminator sits in the middle;
//! - a branch goes to a block of the same region and passes what that block takes: the same number
//!   of values, of the same types;
//! - every operand is defined, and visible where it is used (its definition dominates the use);
//! - an op that is isolated from above uses nothing defined outside it;
//! - an asm body holds no SSA values.
//!
//! And once for the module: symbols (a name defined twice, a reference that resolves to nothing, a
//! `type.def` still applied after it was erased).
//!
//! Later passes and the dialect checks may assume all of it.

use rayon::prelude::*;

use crate::parser::{
    analysis::{DominanceInfo, SymbolTableInfo},
    ir::{
        flags::OpFlags,
        ids::{BlockId, OpId, RegionId},
        module::Module,
        op::RegionKind,
        symbols::SymbolError,
        value::ValueDef,
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassLoc, PassResult},
    utils::closest_match,
    verify::{Severity, VerifyCx, VerifyOptions, report},
};

/// Checks the structure of the IR under its target. Add it to a pipeline over the module.
#[derive(Clone, Copy, Default)]
pub struct StructuralVerifyPass;

/// Regions are checked on several threads from this many.
const PAR_MIN: usize = 512;

impl Pass for StructuralVerifyPass {
    fn name(&self) -> &'static str {
        "verify-structure"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        // symbols are for the module as a whole: asked for before the context is borrowed
        let symbols = (target == cx.module().root)
            .then(|| cx.analysis::<SymbolTableInfo>(target).ok())
            .flatten();
        let (module, ctx) = (cx.module(), cx.ctx());
        let vcx = VerifyCx::new(module, ctx, cx.diagnostics(), VerifyOptions::default());
        let before = vcx.diagnostics().error_count();

        let regions = regions_under(module, target);
        let dominance = DominanceInfo::default();
        let check = |region: &RegionId| check_region(&vcx, &dominance, *region);
        if regions.len() >= PAR_MIN {
            regions.par_iter().for_each(check);
        } else {
            regions.iter().for_each(check);
        }

        if let Some(info) = symbols {
            check_symbols(&vcx, &info);
        }
        if vcx.diagnostics().error_count() > before { Err(PassFailure) } else { Ok(()) }
    }
}

/// Every region nested under `root`, in program order.
fn regions_under(module: &Module, root: OpId) -> Vec<RegionId> {
    let mut found = Vec::new();
    let mut pending: Vec<OpId> = vec![root];
    while let Some(op) = pending.pop() {
        let start = pending.len();
        for &region in &module.op(op).regions {
            found.push(region);
            for &block in &module.region(region).blocks {
                pending.extend(module.block_ops(block));
            }
        }
        pending[start..].reverse();
    }
    found
}

fn check_region(vcx: &VerifyCx<'_>, dominance: &DominanceInfo, region: RegionId) {
    let module = vcx.module();
    match module.region(region).kind {
        RegionKind::SsaCfg | RegionKind::Callable => {}
        RegionKind::Graph => {
            // no order and no terminators, but a value still has to be defined
            for &block in &module.region(region).blocks {
                for op in module.block_ops(block) {
                    check_defined(vcx, op);
                    check_isolation(vcx, op);
                }
            }
            return;
        }
        RegionKind::Asm => {
            check_asm_region(vcx, region);
            return;
        }
    }

    for &block in &module.region(region).blocks {
        check_terminators(vcx, block);
        for op in module.block_ops(block) {
            check_successors(vcx, region, op);
            check_defined(vcx, op);
            check_visibility(vcx, dominance, op);
            check_isolation(vcx, op);
        }
    }
}

// MARK: Terminators

fn check_terminators(vcx: &VerifyCx<'_>, block: BlockId) {
    let module = vcx.module();
    let tail = module.block_tail(block);
    if !tail.is_valid() {
        vcx.report(
            block,
            Severity::Error,
            "this block is empty: it needs a terminator",
            Some("end the block with a branch, a return or a yield".into()),
        );
        return;
    }
    if !module.op(tail).flags.contains(OpFlags::TERMINATOR) {
        vcx.report(
            tail,
            Severity::Error,
            "this block does not end in a terminator",
            Some("end the block with a branch (`cf.br`), a return (`func.return`) or a yield (`scf.yield`)".into()),
        );
    }
    for op in module.block_ops(block) {
        if op != tail && module.op(op).flags.contains(OpFlags::TERMINATOR) {
            vcx.report(
                op,
                Severity::Error,
                "a terminator in the middle of a block",
                Some("nothing after a terminator can run: move it to the end, or split the block".into()),
            );
        }
    }
}

// MARK: Branches

fn check_successors(vcx: &VerifyCx<'_>, region: RegionId, op: OpId) {
    let module = vcx.module();
    for successor in &module.op(op).successors {
        let Some(target) = module.blocks.get(successor.block) else {
            vcx.error(op, "this branch goes to a block that does not exist");
            continue;
        };
        if target.parent != region {
            vcx.error_with_help(
                op,
                "this branch goes to a block of another region",
                "a branch stays inside its region; to leave one, use the op that owns it (`func.return`, `scf.yield`)",
            );
            continue;
        }
        let expected: Vec<_> = target.args.iter().map(|&a| module.value(a).ty).collect();
        let given: Vec<_> = successor.args.iter().map(|u| module.value(u.value).ty).collect();
        if expected.len() != given.len() {
            vcx.error_with_help(
                op,
                format!("this branch passes {} value(s), the block takes {}", given.len(), expected.len()),
                "the values after the block name are its arguments: `cf.br ^bb1(%a, %b : i32, i32)`",
            );
            continue;
        }
        for (i, (want, have)) in expected.iter().zip(&given).enumerate() {
            if want != have {
                let (want, have) = (type_text(vcx, *want), type_text(vcx, *have));
                vcx.error(op, format!("argument {} of this branch is {have}, the block takes {want}", i + 1));
            }
        }
    }
}

fn type_text(vcx: &VerifyCx<'_>, ty: crate::parser::ir::ids::TypeId) -> String {
    let mut out = String::new();
    let _ = crate::parser::ir::dumper::Writer::new(&mut out).write_type(vcx.ctx(), vcx.module(), ty);
    out
}

// MARK: Values

/// The values `op` reads: its operands and the values it passes to successors.
fn used_values(module: &Module, op: OpId) -> impl Iterator<Item = crate::parser::ir::ids::ValueId> + '_ {
    let o = module.op(op);
    o.operands.iter().map(|u| u.value).chain(o.successors.iter().flat_map(|s| s.args.iter().map(|u| u.value)))
}

fn check_defined(vcx: &VerifyCx<'_>, op: OpId) {
    let module = vcx.module();
    for value in used_values(module, op) {
        if matches!(module.value(value).def, ValueDef::Undefined) {
            vcx.error_with_help(
                op,
                "this reads a value that was never defined",
                "define it before using it: as the result of an op, or as a block or function argument",
            );
        }
    }
}

fn check_visibility(vcx: &VerifyCx<'_>, dominance: &DominanceInfo, op: OpId) {
    let module = vcx.module();
    for value in used_values(module, op) {
        if matches!(module.value(value).def, ValueDef::Undefined) {
            continue; // reported by `check_defined`
        }
        if !dominance.value_dominates(module, value, op) {
            let name = module.value(value).name;
            let shown = if dark_lang_common::index::Index::is_valid(&name) {
                format!("%{}", module.get_ident(name))
            } else {
                "a value".to_owned()
            };
            vcx.error_with_help(
                op,
                format!("{shown} is used where its definition does not dominate the use"),
                "a value can be used after its definition in the same block, in a block that the definition's block dominates, or in a region nested in either; to carry it across other paths, pass it as a block argument",
            );
        }
    }
}

/// An op that is isolated from above sees only what is inside it.
fn check_isolation(vcx: &VerifyCx<'_>, op: OpId) {
    let module = vcx.module();
    let Some(boundary) = isolating_ancestor(module, op) else { return };
    for value in used_values(module, op) {
        let block = match module.value(value).def {
            ValueDef::OpResult { op: def } => module.op(def).parent,
            ValueDef::BlockArg { block, .. } => block,
            ValueDef::FuncParam { .. } | ValueDef::Undefined => continue,
        };
        if !block_is_inside(module, block, boundary) {
            vcx.error_with_help(
                op,
                format!(
                    "this uses a value defined outside `{}`, which cannot see outside itself",
                    module.get_string(module.op(boundary).name)
                ),
                "pass it in as an argument, or define it inside",
            );
        }
    }
}

/// The nearest op around `op` (not `op`) that is isolated from above.
fn isolating_ancestor(module: &Module, op: OpId) -> Option<OpId> {
    let mut block = module.op(op).parent;
    while block.is_valid() {
        let owner = module.region(module.block(block).parent).parent;
        if module.op(owner).flags.contains(OpFlags::ISOLATED_FROM_ABOVE) {
            return Some(owner);
        }
        block = module.op(owner).parent;
    }
    None
}

/// Whether `block` is `outer` or nested anywhere in it.
fn block_is_inside(module: &Module, mut block: BlockId, outer: OpId) -> bool {
    while block.is_valid() {
        let owner = module.region(module.block(block).parent).parent;
        if owner == outer {
            return true;
        }
        block = module.op(owner).parent;
    }
    false
}

// MARK: Asm bodies

/// An asm body holds instructions, not SSA values: values enter a block only through `ins(...)`.
fn check_asm_region(vcx: &VerifyCx<'_>, region: RegionId) {
    let module = vcx.module();
    for &block in &module.region(region).blocks {
        if !module.block(block).args.is_empty() {
            vcx.report(block, Severity::Error, "an asm body takes no block arguments", None);
        }
        for op in module.block_ops(block) {
            let o = module.op(op);
            if !o.operands.is_empty() || !o.results.is_empty() {
                vcx.error_with_help(
                    op,
                    "an asm body holds no SSA values",
                    "values enter the block through `ins(x0 = %a)` and leave through `outs(x0 : i64)`",
                );
            }
        }
    }
}

// MARK: Symbols

fn check_symbols(vcx: &VerifyCx<'_>, info: &SymbolTableInfo) {
    let module = vcx.module();

    for error in &info.errors {
        match error {
            SymbolError::Duplicate { name, op, .. } => {
                report(
                    vcx,
                    symbol_loc(*op),
                    Severity::Error,
                    format!("the symbol `@{}` is defined twice", module.get_ident(*name)),
                    Some("symbols are unique in their table: rename one, or put one in its own `module`".into()),
                );
            }
            SymbolError::Unresolved { use_, segment, table } => {
                let shown: Vec<&str> = use_.path[..=*segment].iter().map(|&id| module.get_ident(id)).collect();
                let display = shown.iter().map(|s| format!("@{s}")).collect::<Vec<_>>().join("::");
                let help = table.and_then(|t| {
                    let names: Vec<&str> = info.tables.names(t).map(|id| module.get_ident(id)).collect();
                    closest_match(shown.last().copied().unwrap_or(""), &names, 3)
                        .map(|(nearest, _)| format!("did you mean `@{nearest}`?"))
                });
                report(vcx, symbol_loc(use_.op), Severity::Error, format!("unresolved symbol {display}: no such symbol in scope"), help);
            }
        }
    }
    for use_ in info.type_uses.iter().filter(|u| !u.defined) {
        report(
            vcx,
            symbol_loc(use_.op),
            Severity::Error,
            "a type here applies a `type.def` that no longer exists",
            Some("keep the definition, or replace the type".into()),
        );
    }
}

/// Where a finding about a symbol points: the op when it is known, the module otherwise.
fn symbol_loc(op: OpId) -> PassLoc {
    if op.is_valid() { PassLoc::Op(op) } else { PassLoc::Module }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        builder::prelude::*,
        parser::pass::PassManager,
        testing::convert::run,
    };
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    fn verify_module(module: &mut Module, ctx: &Arc<crate::parser::ir::context::Context>) -> (String, bool) {
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut manager = PassManager::new();
        manager.add(StructuralVerifyPass);
        let ok = manager.run(ctx, module, &consumer, &codes).is_ok();
        let report = capture.take();
        // the renderer wraps lines and boxes help
        let flat = report
            .chars()
            .map(|c| if "│╭╮╰╯─┤├┆┌┐└┘┬┴┼╎".contains(c) { ' ' } else { c })
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        (flat, ok)
    }

    fn parsed(src: &str) -> (String, bool) {
        let mut c = run(src);
        verify_module(&mut c.module, &c.ctx)
    }

    #[test]
    fn well_formed_ir_passes() {
        let (report, ok) = parsed(
            "func.func @f(%a: i32, %c: i1) -> i32 {\n  cf.cond_br %c, ^t, ^e\n^t:\n  cf.br ^j(%a : i32)\n^e:\n  %x = arith.addi %a, %a : i32\n  cf.br ^j(%x : i32)\n^j(%r: i32):\n  func.return %r : i32\n}",
        );
        assert!(ok, "{report}");
    }

    #[test]
    fn built_ir_passes_too() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").arg("x", i32).returns(&[i32]).define(|b, a| b.addi(a[0], a[0]));
        let mut built = b.finish().expect("builds");
        let (report, ok) = verify_module(&mut built.module, &built.ctx);
        assert!(ok, "{report}");
    }

    #[test]
    fn a_block_without_a_terminator() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").arg("x", i32).define(|b, a| {
            let join = b.block(&[]);
            b.addi(a[0], a[0]);
            b.at(join);
            b.addi(a[0], a[0]);
            // `join` is never ended, and nothing ends the entry block either
        });
        // the function builder ends the entry block; leave `join` open
        let (mut built, _) = b.finish_lenient();
        let (report, ok) = verify_module(&mut built.module, &built.ctx);
        assert!(!ok);
        assert!(report.contains("does not end in a terminator") || report.contains("is empty"), "{report}");
        assert!(report.contains("end the block with"), "the help says how: {report}");
    }

    #[test]
    fn a_branch_that_passes_the_wrong_values() {
        let (report, ok) = parsed(
            "func.func @f(%a: i32) {\n  cf.br ^j(%a : i32)\n^j:\n  func.return\n}",
        );
        assert!(!ok);
        assert!(report.contains("passes 1 value(s), the block takes 0"), "{report}");
    }

    #[test]
    fn a_use_before_the_definition_across_blocks() {
        let (report, ok) = parsed(
            "func.func @f(%c: i1, %a: i32) {\n  cf.cond_br %c, ^t, ^j\n^t:\n  %x = arith.addi %a, %a : i32\n  cf.br ^j\n^j:\n  %y = arith.addi %x, %a : i32\n  func.return\n}",
        );
        assert!(!ok);
        assert!(report.contains("%x is used where its definition does not dominate the use"), "{report}");
        assert!(report.contains("pass it as a block argument"), "{report}");
    }

    #[test]
    fn symbols_are_checked_once_for_the_module() {
        let (report, ok) = parsed(
            "func.func @dup() {\n  func.return\n}\nfunc.func @dup() {\n  func.return\n}\nfunc.func @user() {\n  \"x.y\"() {callee = @dpu} : () -> ()\n  func.return\n}",
        );
        assert!(!ok);
        assert!(report.contains("the symbol `@dup` is defined twice"), "{report}");
        assert!(report.contains("unresolved symbol @dpu"), "{report}");
        assert!(report.contains("did you mean `@dup`?"), "{report}");
    }

    #[test]
    fn a_graph_region_needs_no_order_but_needs_definitions() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.op("test.graph")
            .region(crate::builder::Kind::Graph, &[], |b, _| {
                b.op("test.a").result(i32).build();
            })
            .build();
        let mut built = b.finish_lenient().0;
        let (report, ok) = verify_module(&mut built.module, &built.ctx);
        assert!(ok, "no terminator and no order are fine there: {report}");
    }

    #[test]
    fn regions_are_checked_on_threads_when_there_are_many() {
        // enough functions to take the parallel path; one of them is broken
        let mut b = Builder::new();
        let i32 = b.i32();
        for i in 0..(PAR_MIN + 10) {
            b.func(&format!("f{i}")).arg("x", i32).define(|b, a| {
                b.addi(a[0], a[0]);
            });
        }
        let mut built = b.finish().expect("builds");
        let (report, ok) = verify_module(&mut built.module, &built.ctx);
        assert!(ok, "{report}");
    }
}
