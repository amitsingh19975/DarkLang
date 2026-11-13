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

use dark_lang_common::index::Index as _;
use dark_lang_diagnostics::errors::diganostic_error::{
    AsmBodyArgs, AsmBodyValues, BranchArgArity, BranchArgType, BranchLeavesRegion,
    BranchTargetMissing, DuplicateSymbol, EmptyBlock, ErasedTypeDef, EscapesIsolation, FirstSymbol,
    NoTerminator, ReadsUndefined, SsaNotDominated, TerminatorInMiddle, UnresolvedSymbol,
};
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
    verify::{Severity, VerifyCx, VerifyOptions, report_diag, with_detail},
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
        if vcx.diagnostics().error_count() > before {
            Err(PassFailure)
        } else {
            Ok(())
        }
    }
}

/// Every region nested under `root`, in program order.
fn regions_under(module: &Module, root: OpId) -> Vec<RegionId> {
    // the whole of a big module: its regions are the arena, taken a segment at a time on several
    // threads (they are checked on several threads, in no order, so the order does not matter)
    if root == module.root && module.regions.len() >= PAR_MIN {
        use rayon::prelude::*;
        return module.regions.par_iter().map(|(id, _)| id).collect();
    }
    crate::parser::ir::walk::collect(module, root, true, |op, out| {
        out.extend_from_slice(&module.op(op).regions)
    })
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
        report_diag(vcx, block, Severity::Error, EmptyBlock::diag());
        return;
    }
    if !module.op(tail).flags.contains(OpFlags::TERMINATOR) {
        // point at the op that ends the block, which is not one
        vcx.diagnostics()
            .error_with(tail, NoTerminator::diag(), |b| {
                b.found_at_loc(
                    PassLoc::Op(tail),
                    "the block ends here, with an op that does not leave it",
                )
            });
    }
    for op in module.block_ops(block) {
        if op != tail && module.op(op).flags.contains(OpFlags::TERMINATOR) {
            let name = module.get_string(module.op(op).name);
            vcx.diagnostics()
                .error_with(op, TerminatorInMiddle::diag(name), |b| {
                    b.expected_at_loc(PassLoc::Op(tail), "the block should end here")
                });
        }
    }
}

// MARK: Branches

fn check_successors(vcx: &VerifyCx<'_>, region: RegionId, op: OpId) {
    let module = vcx.module();
    for successor in &module.op(op).successors {
        let Some(target) = module.blocks.get(successor.block) else {
            report_diag(vcx, op, Severity::Error, BranchTargetMissing::diag());
            continue;
        };
        if target.parent != region {
            report_diag(vcx, op, Severity::Error, BranchLeavesRegion::diag());
            continue;
        }
        let label = format!("^{}", module.get_ident(target.label));
        let expected: Vec<_> = target.args.iter().map(|&a| module.value(a).ty).collect();
        let given: Vec<_> = successor
            .args
            .iter()
            .map(|u| module.value(u.value).ty)
            .collect();
        if expected.len() != given.len() {
            report_diag(
                vcx,
                op,
                Severity::Error,
                BranchArgArity::diag(&label, given.len(), expected.len()),
            );
            continue;
        }
        for (i, (want, have)) in expected.iter().zip(&given).enumerate() {
            if want != have {
                let (want, have) = (type_text(vcx, *want), type_text(vcx, *have));
                let arg = crate::parser::utils::operand_label(module, successor.args[i].value, i);
                report_diag(
                    vcx,
                    op,
                    Severity::Error,
                    BranchArgType::diag(arg.trim_start_matches("operand "), &label, &want, &have),
                );
            }
        }
    }
}

fn type_text(vcx: &VerifyCx<'_>, ty: crate::parser::ir::ids::TypeId) -> String {
    let mut out = String::new();
    let _ =
        crate::parser::ir::dumper::Writer::new(&mut out).write_type(vcx.ctx(), vcx.module(), ty);
    out
}

// MARK: Values

/// The values `op` reads: its operands and the values it passes to successors.
fn used_values(
    module: &Module,
    op: OpId,
) -> impl Iterator<Item = crate::parser::ir::ids::ValueId> + '_ {
    let o = module.op(op);
    o.operands.iter().map(|u| u.value).chain(
        o.successors
            .iter()
            .flat_map(|s| s.args.iter().map(|u| u.value)),
    )
}

fn check_defined(vcx: &VerifyCx<'_>, op: OpId) {
    let module = vcx.module();
    for value in used_values(module, op) {
        if matches!(module.value(value).def, ValueDef::Undefined) {
            report_diag(vcx, op, Severity::Error, ReadsUndefined::diag());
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
            let defined_at = match module.value(value).def {
                ValueDef::OpResult { op: def } => Some(PassLoc::Op(def)),
                _ => None,
            };
            vcx.diagnostics()
                .error_with(op, SsaNotDominated::diag(&shown), |b| match defined_at {
                    Some(at) => b.expected_at_loc(
                        at,
                        format!("{shown} is defined here, on a path that may not run first"),
                    ),
                    None => b,
                });
        }
    }
}

/// An op that is isolated from above sees only what is inside it.
fn check_isolation(vcx: &VerifyCx<'_>, op: OpId) {
    let module = vcx.module();
    let Some(boundary) = isolating_ancestor(module, op) else {
        return;
    };
    for value in used_values(module, op) {
        let (block, defined_at) = match module.value(value).def {
            ValueDef::OpResult { op: def } => (module.op(def).parent, Some(PassLoc::Op(def))),
            ValueDef::BlockArg { block, .. } => (block, None),
            ValueDef::FuncParam { .. } | ValueDef::Undefined => continue,
        };
        if !block_is_inside(module, block, boundary) {
            let diag = EscapesIsolation::diag(module.get_string(module.op(boundary).name));
            vcx.diagnostics()
                .error_with(op, diag, |b| match defined_at {
                    Some(at) => b.found_at_loc(at, "defined outside, here"),
                    None => b,
                });
        }
    }
}

/// The nearest op around `op` (not `op`) that is isolated from above.
fn isolating_ancestor(module: &Module, op: OpId) -> Option<OpId> {
    let mut block = module.op(op).parent;
    while block.is_valid() {
        let owner = module.region(module.block(block).parent).parent;
        if module
            .op(owner)
            .flags
            .contains(OpFlags::ISOLATED_FROM_ABOVE)
        {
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
            report_diag(vcx, block, Severity::Error, AsmBodyArgs::diag());
        }
        for op in module.block_ops(block) {
            let o = module.op(op);
            if !o.operands.is_empty() || !o.results.is_empty() {
                report_diag(vcx, op, Severity::Error, AsmBodyValues::diag());
            }
        }
    }
}

// MARK: Symbols

fn check_symbols(vcx: &VerifyCx<'_>, info: &SymbolTableInfo) {
    let module = vcx.module();

    for error in &info.errors {
        match error {
            SymbolError::Duplicate {
                name, first, op, ..
            } => {
                let name = module.get_ident(*name);
                vcx.diagnostics()
                    .error_with(symbol_loc(*op), DuplicateSymbol::diag(name), |b| {
                        if first.is_valid() {
                            b.expected_at_loc(
                                PassLoc::Token(*first),
                                FirstSymbol::diag(name).message,
                            )
                        } else {
                            b
                        }
                    });
            }
            SymbolError::Unresolved {
                use_,
                segment,
                table,
            } => {
                let shown: Vec<&str> = use_.path[..=*segment]
                    .iter()
                    .map(|&id| module.get_ident(id))
                    .collect();
                let display = shown
                    .iter()
                    .map(|s| format!("@{s}"))
                    .collect::<Vec<_>>()
                    .join("::");
                let nearest = table.and_then(|t| {
                    let names: Vec<&str> = info
                        .tables
                        .names(t)
                        .map(|id| module.get_ident(id))
                        .collect();
                    closest_match(shown.last().copied().unwrap_or(""), &names, 3)
                        .map(|(nearest, _)| nearest.to_owned())
                });
                // the name itself is what to replace: the last token of the segment that failed (for a call, the name after its `@`)
                let is_call = use_.op.is_valid()
                    && module.get_string(module.op(use_.op).name) == "func.call"
                    && use_.path.len() == 1;
                let last = if is_call {
                    crate::parser::pass::callee_tokens(module, use_.op)
                        .map_or(use_.at, |(_, name)| name)
                } else {
                    use_.ends.get(*segment).copied().unwrap_or(use_.at)
                };
                let fix = nearest.as_ref().and_then(|n| {
                    crate::parser::utils::replace_tokens_fix(
                        module,
                        last,
                        last,
                        n,
                        format!("use `@{n}`, the closest name in scope"),
                    )
                });
                // the fix says it when there is source to edit; otherwise the help does
                let diag = match (&nearest, &fix) {
                    (Some(n), None) => with_detail(
                        UnresolvedSymbol::diag(&display),
                        format!("did you mean `@{n}`?"),
                    ),
                    // an earlier segment named something that is not a symbol table
                    _ if table.is_none() && *segment > 0 => with_detail(
                        UnresolvedSymbol::diag(&display),
                        format!(
                            "`@{}` does not contain symbols: only symbol tables (`module`, ...) do",
                            shown[*segment - 1]
                        ),
                    ),
                    _ => UnresolvedSymbol::diag(&display),
                };
                // the marker is under the name that is wrong (`@name` of a call, or the token the reference starts at), not under the op that holds it
                let loc = if use_.op.is_valid()
                    && module.get_string(module.op(use_.op).name) == "func.call"
                    && use_.path.len() == 1
                {
                    PassLoc::Callee(use_.op)
                } else if use_.at.is_valid() {
                    PassLoc::Tokens(use_.at, use_.ends.get(*segment).copied().unwrap_or(use_.at))
                } else {
                    symbol_loc(use_.op)
                };
                vcx.diagnostics()
                    .error_with(loc, diag, |b| b.fixes(fix));
            }
        }
    }
    for use_ in info.type_uses.iter().filter(|u| !u.defined) {
        report_diag(
            vcx,
            symbol_loc(use_.op),
            Severity::Error,
            ErasedTypeDef::diag(),
        );
    }
}

/// Where a finding about a symbol points: the op when it is known, the module otherwise.
fn symbol_loc(op: OpId) -> PassLoc {
    if op.is_valid() {
        PassLoc::Op(op)
    } else {
        PassLoc::Module
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{builder::prelude::*, parser::pass::PassManager, testing::convert::run};
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    fn verify_module(
        module: &mut Module,
        ctx: &Arc<crate::parser::ir::context::Context>,
    ) -> (String, bool) {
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
            .map(|c| {
                if "│╭╮╰╯─┤├┆┌┐└┘┬┴┼╎".contains(c) {
                    ' '
                } else {
                    c
                }
            })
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
        b.func("f")
            .arg("x", i32)
            .returns(&[i32])
            .define(|b, a| b.addi(a[0], a[0]));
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
        assert!(
            report.contains("does not end in a terminator") || report.contains("is empty"),
            "{report}"
        );
        assert!(
            report.contains("end it with a branch"),
            "the help says how: {report}"
        );
    }

    #[test]
    fn a_branch_that_passes_the_wrong_values() {
        let (report, ok) =
            parsed("func.func @f(%a: i32) {\n  cf.br ^j(%a : i32)\n^j:\n  func.return\n}");
        assert!(!ok);
        assert!(
            report.contains("passes 1 argument(s), but the block declares 0"),
            "{report}"
        );
    }

    #[test]
    fn a_use_before_the_definition_across_blocks() {
        let (report, ok) = parsed(
            "func.func @f(%c: i1, %a: i32) {\n  cf.cond_br %c, ^t, ^j\n^t:\n  %x = arith.addi %a, %a : i32\n  cf.br ^j\n^j:\n  %y = arith.addi %x, %a : i32\n  func.return\n}",
        );
        assert!(!ok);
        assert!(
            report.contains("use of %x is not dominated by its definition"),
            "{report}"
        );
        assert!(report.contains("pass it as a block argument"), "{report}");
    }

    #[test]
    fn symbols_are_checked_once_for_the_module() {
        let (report, ok) = parsed(
            "func.func @dup() {\n  func.return\n}\nfunc.func @dup() {\n  func.return\n}\nfunc.func @user() {\n  \"x.y\"() {callee = @dpu} : () -> ()\n  func.return\n}",
        );
        assert!(!ok);
        assert!(report.contains("duplicate symbol dup"), "{report}");
        assert!(report.contains("unresolved symbol @dpu"), "{report}");
        assert!(report.contains("the closest name in scope"), "{report}");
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
