//! The greedy driver: apply patterns until nothing applies.

use dark_lang_adt::sync_bump::SyncBump;
use rayon::prelude::*;

use crate::parser::{
    ir::{context::Context, ids::OpId, module::Module},
    pass::{PassCx, PassResult},
    rewrite::{
        fold::{FoldOutcome, Folder},
        matchers::Matchers,
        pattern::Applied,
        rewriter::Rewriter,
        set::FrozenPatternSet,
        worklist::Worklist,
    },
};

#[derive(Debug, Clone)]
pub struct GreedyConfig {
    /// Rounds over the worklist before giving up; a round ends when the list is empty. Most inputs
    /// converge in two.
    pub max_iterations: u32,
    /// Hard cap on pattern applications, so a pair of patterns that undo each other ends.
    pub max_applications: usize,
    /// Fold before matching (needs a `Folder`).
    pub fold: bool,
    /// Erase ops that are pure and unused as they are found.
    pub erase_trivially_dead: bool,
    /// Only seed the worklist with ops something can act on, deciding it with the patterns'
    /// `filter`s, in parallel for big modules.
    pub prefilter: bool,
    /// After a round that changed something, walk the whole module once more to confirm nothing
    /// else applies. The worklist already re-queues the ops a rewrite touches, so patterns that
    /// only look at an op and its neighbours reach the fixpoint without it: turn this off for them.
    pub reseed: bool,
}

impl Default for GreedyConfig {
    fn default() -> Self {
        GreedyConfig {
            max_iterations: 10,
            max_applications: usize::MAX,
            fold: true,
            erase_trivially_dead: true,
            prefilter: true,
            reseed: true,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GreedyResult {
    pub changed: bool,
    /// A round changed nothing. False when a limit was hit first.
    pub converged: bool,
    pub applications: usize,
    pub folds: usize,
    pub erased_dead: usize,
}

/// Seeding is spread over threads from this many ops.
const PAR_SEED: usize = 16 * 1024;

/// Applies `patterns` to the ops under `target` until none applies.
///
/// A round:
/// 1. **Seed** the worklist with the ops under `target` in reverse program order, so popping goes
///    top to bottom. With `prefilter`, ops that no pattern's `filter` accepts, that cannot fold and
///    that are not dead are left out (found in parallel for big modules).
/// 2. **Pop** an op (erased ids are skipped). If it is pure and unused, erase it.
/// 3. **Fold** it, if there is a `Folder`: replace it by existing values or by materialized
///    constants.
/// 4. **Try its bucket** (`patterns.for_op`), best benefit first. The first that applies ends the
///    attempt, and what it touched is queued.
/// 5. The round ends when the list is empty. A round that changed nothing means converged.
///
/// The worklist, the touched list and the use index (the `Editor`'s) live for the whole call and
/// are reused by every round, so the number of allocations does not grow with the number of ops.
/// Statistics are counted per pattern name and reported once at the end.
pub fn apply_patterns_greedily(
    cx: &mut PassCx<'_>,
    target: OpId,
    patterns: &FrozenPatternSet,
    folder: Option<&dyn Folder>,
    config: &GreedyConfig,
) -> PassResult<GreedyResult> {
    apply_patterns_to(cx, &[target], target, patterns, folder, config)
}

/// [`apply_patterns_greedily`] over only the ops under each of `roots` (not the module around
/// them): the second round of optimization visits just the functions `specialize` made. `skip` is an
/// op that is never itself rewritten (the target of the pass; none when there is no such op).
pub fn apply_patterns_to(
    cx: &mut PassCx<'_>,
    roots: &[OpId],
    skip: OpId,
    patterns: &FrozenPatternSet,
    folder: Option<&dyn Folder>,
    config: &GreedyConfig,
) -> PassResult<GreedyResult> {
    let target = skip;
    // a plain reference: it does not borrow `cx`, which the editor is about to
    let ctx: &Context = cx.ctx;
    let scratch: &SyncBump = cx.scratch;
    let mut result = GreedyResult::default();
    let mut stats: Vec<(&'static str, u64)> = Vec::new();
    let mut worklist = Worklist::default();
    let mut touched: Vec<OpId> = Vec::new();

    // look before editing: a module with nothing for the patterns to do (already simplified, as
    // the second round and a rerun find it) is not given a use index, a worklist or a walk
    let mut first: Option<Vec<OpId>> = None;
    if config.prefilter {
        let seeds: Vec<OpId> = roots
            .iter()
            .flat_map(|&root| {
                seed(
                    cx.module(),
                    ctx,
                    root,
                    patterns,
                    folder.filter(|_| config.fold),
                    config,
                )
            })
            .collect();
        if seeds.is_empty() {
            result.converged = true;
            return Ok(result);
        }
        first = Some(seeds);
    }

    {
        let editor = cx.edit()?;
        let mut rw = Rewriter::new(editor, ctx, &mut worklist, &mut touched, scratch);
        let mut rounds = 0;
        'rounds: loop {
            if rounds >= config.max_iterations {
                break;
            }
            rounds += 1;

            let seeds: Vec<OpId> = match first.take() {
                Some(seeds) => seeds,
                None => roots
                    .iter()
                    .flat_map(|&root| {
                        seed(
                            rw.module(),
                            ctx,
                            root,
                            patterns,
                            folder.filter(|_| config.fold),
                            config,
                        )
                    })
                    .collect(),
            };
            for &op in seeds.iter().rev() {
                rw.worklist.push(op);
            }

            let mut changed = false;
            while let Some(op) = rw.worklist.pop(rw.editor.module()) {
                if result.applications >= config.max_applications {
                    break 'rounds;
                }
                if process(
                    &mut rw,
                    op,
                    target,
                    patterns,
                    folder,
                    config,
                    &mut result,
                    &mut stats,
                ) {
                    changed = true;
                }
            }
            if !changed || !config.reseed {
                result.converged = true;
                break;
            }
        }
        result.changed = result.applications + result.folds + result.erased_dead > 0;
    }

    for (name, count) in stats {
        cx.stat(name, count);
    }
    if result.folds > 0 {
        cx.stat("folded", result.folds as u64);
    }
    if result.erased_dead > 0 {
        cx.stat("erased-dead", result.erased_dead as u64);
    }
    Ok(result)
}

/// The ops under `target` worth looking at, in program order: those some pattern could apply to,
/// that the folder might fold (`Folder::may_fold`), and that are dead (a pure op nothing uses).
/// Anything else is looked at only if a rewrite touches it.
///
/// Reads the module alone (no use index): which values are used is found with one pass over the
/// operands, in parallel for a big module.
fn seed(
    module: &Module,
    ctx: &Context,
    target: OpId,
    patterns: &FrozenPatternSet,
    folder: Option<&dyn Folder>,
    config: &GreedyConfig,
) -> Vec<OpId> {
    use std::sync::atomic::{AtomicBool, Ordering};

    let ops = crate::parser::ir::walk::ops_under(module, target);
    if !config.prefilter {
        return ops;
    }
    let parallel = ops.len() >= PAR_SEED;
    let used: Vec<AtomicBool> = if config.erase_trivially_dead {
        let used: Vec<AtomicBool> = (0..module.values.slots())
            .map(|_| AtomicBool::new(false))
            .collect();
        let mark = |op: &OpId| {
            let data = module.op(*op);
            let reads = data.operands.iter().map(|u| u.value).chain(
                data.successors
                    .iter()
                    .flat_map(|s| s.args.iter().map(|u| u.value)),
            );
            for value in reads {
                if let Some(flag) = used.get(dark_lang_adt::arena::ArenaKey::index(value) as usize)
                {
                    flag.store(true, Ordering::Relaxed);
                }
            }
        };
        if parallel {
            ops.par_iter().for_each(mark)
        } else {
            ops.iter().for_each(mark)
        }
        used
    } else {
        Vec::new()
    };
    let dead = |op: OpId| {
        let data = module.op(op);
        if data.parent.is_valid() {
            let reg = module.block(data.parent).parent;
            if module.region(reg).kind == crate::parser::ir::op::RegionKind::Asm {
                return false;
            }
        }
        if data.results.is_empty() && module.get_string(data.name) == "asm.block" {
            return false;
        }
        !data.flags.has_side_effects()
            && !data.flags.intersects(
                crate::parser::ir::flags::OpFlags::TERMINATOR
                    | crate::parser::ir::flags::OpFlags::SYMBOL
                    | crate::parser::ir::flags::OpFlags::SYMBOL_TABLE,
            )
            && data.results.iter().all(|(r, _)| {
                !used[dark_lang_adt::arena::ArenaKey::index(*r) as usize].load(Ordering::Relaxed)
            })
    };
    let wanted = |op: &OpId| {
        let m = Matchers::new(module, ctx);
        patterns.may_match(&m, *op)
            || folder.is_some_and(|f| f.may_fold(&m, *op))
            || (config.erase_trivially_dead && dead(*op))
    };
    if parallel {
        ops.into_par_iter().filter(wanted).collect()
    } else {
        ops.into_iter().filter(wanted).collect()
    }
}

/// One op: erase if dead, fold if it can, else the first pattern that applies. Whether it changed
/// anything.
#[allow(clippy::too_many_arguments)]
fn process(
    rw: &mut Rewriter<'_, '_>,
    op: OpId,
    target: OpId,
    patterns: &FrozenPatternSet,
    folder: Option<&dyn Folder>,
    config: &GreedyConfig,
    result: &mut GreedyResult,
    stats: &mut Vec<(&'static str, u64)>,
) -> bool {
    if op == target {
        return false;
    }

    if config.erase_trivially_dead && rw.m().is_trivially_dead(op) {
        rw.erase(op);
        rw.finish_pattern();
        result.erased_dead += 1;
        return true;
    }

    if config.fold {
        if let Some(folder) = folder {
            if try_fold(rw, op, folder) {
                rw.finish_pattern();
                result.folds += 1;
                return true;
            }
        }
    }

    // `patterns` borrows only the frozen set, so the rewriter is free to edit while it is walked
    for pattern in patterns.for_op(rw.module(), op) {
        if !pattern.filter(&rw.m(), op) {
            continue;
        }
        let log_before = rw.editor.log_len();
        // what a pattern makes of this op is, to the user, this op
        let loc = rw.module().op(op).loc;
        rw.set_loc(loc);
        match pattern.apply(rw, op) {
            Applied::Done => {
                rw.finish_pattern();
                result.applications += 1;
                match stats.iter_mut().find(|(n, _)| *n == pattern.name()) {
                    Some((_, count)) => *count += 1,
                    None => stats.push((pattern.name(), 1)),
                }
                return true;
            }
            Applied::NoMatch => {
                debug_assert_eq!(
                    rw.editor.log_len(),
                    log_before,
                    "pattern `{}` edited the IR and then reported no match: decide before you mutate",
                    pattern.name()
                );
                rw.abandon_pattern();
            }
        }
    }
    false
}

fn try_fold(rw: &mut Rewriter<'_, '_>, op: OpId, folder: &dyn Folder) -> bool {
    match folder.fold(&rw.m(), op) {
        FoldOutcome::None => false,
        FoldOutcome::Values(values) => {
            if values.len() != rw.results(op).len() {
                return false;
            }
            rw.replace(op, &values).is_some()
        }
        FoldOutcome::Constants(constants) => {
            if constants.len() != rw.results(op).len() {
                return false;
            }
            // make every constant first: one that cannot be made leaves the op as it was
            let mut specs = Vec::with_capacity(constants.len());
            for (value, ty) in constants {
                match folder.materialize(value, ty) {
                    Some(spec) => specs.push(spec),
                    None => return false,
                }
            }
            let mut values =
                dark_lang_adt::sync_bump::ArenaVec::with_capacity_in(specs.len(), rw.scratch());
            for spec in specs {
                let made = rw.create_before(op, spec);
                values.push(rw.results(made)[0]);
            }
            rw.replace(op, values.as_slice()).is_some()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        builder::prelude::*,
        instrument::StatisticsHook,
        parser::{
            ir::{attr::AttrValue, loc::TokenSpanIndex},
            pass::PassManager,
            rewrite::{
                fold::{FoldOutcome, Folder},
                pass::PatternPass,
                pattern::no_match,
                rewriter::OpSpec,
                set::PatternSet,
            },
        },
    };

    fn run(manager: &mut PassManager, built: &mut crate::builder::Built) {
        let consumer: Arc<dyn dark_lang_diagnostics::consumer::Consumer> =
            dark_lang_diagnostics::consumer::StringConsumer::new();
        let codes = dark_lang_diagnostics::code_registry();
        manager
            .run(&built.ctx, &mut built.module, &consumer, &codes)
            .expect("the run succeeds");
    }

    /// `x + 0 -> x`
    fn add_zero(set: &mut PatternSet) {
        set.on("arith.addi").named("add-zero").run(|rw, op| {
            let [lhs, rhs] = rw.operands(op)?;
            if rw.const_int(rhs)? != 0 {
                return no_match();
            }
            rw.replace(op, &[lhs])
        });
    }

    /// `f(x) = ((x + 0) + 0) + 0`
    fn adds_of_zero(n: usize) -> crate::builder::Built {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").arg("x", i32).returns(&[i32]).define(|b, a| {
            let mut v = a[0];
            for _ in 0..n {
                let zero = b.const_int(i32, 0);
                v = b.addi(v, zero);
            }
            v
        });
        b.finish().expect("builds")
    }

    #[test]
    fn a_pattern_rewrites_until_nothing_applies_and_the_dead_ops_go() {
        let mut built = adds_of_zero(3);
        let mut set = PatternSet::new();
        add_zero(&mut set);
        let mut m = PassManager::new();
        m.add(PatternPass::new("canonicalize", set));
        run(&mut m, &mut built);
        assert_eq!(
            built.text(),
            "func.func @f(%x: i32) -> i32 {\n  func.return %x : i32\n}\n"
        );
    }

    #[test]
    fn replace_with_makes_the_new_op_and_users_follow() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").arg("x", i32).returns(&[i32]).define(|b, a| {
            let two = b.const_int(i32, 2);
            b.muli(a[0], two)
        });
        let mut built = b.finish().expect("builds");
        let mut set = PatternSet::new();
        // x * 2 -> x + x
        set.on("arith.muli").named("double").run(|rw, op| {
            let [x, two] = rw.operands(op)?;
            if rw.const_int(two)? != 2 {
                return no_match();
            }
            let ty = rw.module().value(rw.results(op)[0]).ty;
            rw.replace_with(op, OpSpec::new("arith.addi").operands(&[x, x]).result(ty))
        });
        let mut m = PassManager::new();
        m.add(PatternPass::new("canonicalize", set));
        run(&mut m, &mut built);
        let text = built.text();
        assert!(text.contains("arith.addi %x, %x : i32"), "{text}");
        assert!(
            !text.contains("muli") && !text.contains("constant"),
            "the multiply and its constant are gone: {text}"
        );
        // the return reads the new value, which is named so the text parses back
        assert!(text.contains("func.return %r"), "{text}");
        crate::testing::convert::round_trip(&text);
    }

    #[test]
    fn the_best_benefit_is_tried_first_and_counted_by_name() {
        let mut built = adds_of_zero(1);
        let mut set = PatternSet::new();
        set.on("arith.addi").named("low").run(|rw, op| {
            let [lhs, _] = rw.operands(op)?;
            rw.replace(op, &[lhs])
        });
        set.on("arith.addi").named("high").benefit(9).run(|rw, op| {
            let [lhs, _] = rw.operands(op)?;
            rw.replace(op, &[lhs])
        });
        let stats = Arc::new(StatisticsHook::with_output(std::io::sink()));
        struct Shared(Arc<StatisticsHook>);
        impl crate::instrument::Instrumentation for Shared {
            fn statistic(&self, pass: &'static str, name: &'static str, delta: u64) {
                self.0.statistic(pass, name, delta);
            }
        }
        let mut m = PassManager::new();
        m.instrument(Shared(stats.clone()));
        m.add(PatternPass::new("canon", set));
        run(&mut m, &mut built);
        assert_eq!(stats.get("canon", "high"), 1);
        assert_eq!(stats.get("canon", "low"), 0);
        assert_eq!(
            stats.get("canon", "erased-dead"),
            1,
            "the constant that nothing reads"
        );
    }

    #[test]
    fn unused_pure_ops_are_erased_and_ops_with_effects_are_kept() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").arg("x", i32).define(|b, a| {
            b.op("test.pure")
                .flags(crate::parser::ir::flags::OpFlags::PURE)
                .operand(a[0])
                .result(i32)
                .build();
            b.op("test.effect").operand(a[0]).result(i32).build();
        });
        let mut built = b.finish_lenient().0;
        let mut m = PassManager::new();
        m.add(PatternPass::new("dce", PatternSet::new()));
        run(&mut m, &mut built);
        let text = built.text();
        assert!(!text.contains("test.pure"), "{text}");
        assert!(text.contains("test.effect"), "{text}");
    }

    struct ConstantFolder;
    impl Folder for ConstantFolder {
        fn fold(&self, m: &Matchers<'_>, op: OpId) -> FoldOutcome {
            if m.name(op) != "arith.addi" {
                return FoldOutcome::None;
            }
            let Some([a, b]) = m.operands::<2>(op) else {
                return FoldOutcome::None;
            };
            let (Some(x), Some(y)) = (m.const_integer(a), m.const_integer(b)) else {
                return FoldOutcome::None;
            };
            let ty = m.module().value(m.results(op)[0]).ty;
            let sum = m
                .module()
                .buf
                .value_store
                .intern_int(rug::Integer::from(x + y));
            let inner = m
                .ctx
                .intern_attr(AttrValue::Int(sum, TokenSpanIndex::INVALID));
            let typed = m.ctx.intern_attr(AttrValue::Typed {
                value: inner,
                ty,
                span: TokenSpanIndex::INVALID,
            });
            FoldOutcome::Constants(vec![(typed, ty)])
        }

        fn materialize(
            &self,
            value: crate::parser::ir::ids::AttrId,
            ty: crate::parser::ir::ids::TypeId,
        ) -> Option<OpSpec> {
            Some(
                OpSpec::new("arith.constant")
                    .result(ty)
                    .attr("value", value),
            )
        }
    }

    #[test]
    fn a_folder_replaces_ops_by_constants() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").returns(&[i32]).define(|b, _| {
            let (two, three) = (b.const_int(i32, 2), b.const_int(i32, 3));
            let five = b.addi(two, three);
            let four = b.const_int(i32, 4);
            b.addi(five, four)
        });
        let mut built = b.finish().expect("builds");
        let mut m = PassManager::new();
        m.add(PatternPass::new("fold", PatternSet::new()).with_folder(Arc::new(ConstantFolder)));
        run(&mut m, &mut built);
        let text = built.text();
        assert!(
            text.contains("arith.constant 9 : i32"),
            "2 + 3 + 4 folded all the way: {text}"
        );
        assert!(!text.contains("addi"), "{text}");
        crate::testing::convert::round_trip(&text);
    }

    #[test]
    fn a_pattern_that_never_settles_stops_at_the_cap() {
        let mut built = adds_of_zero(1);
        let mut set = PatternSet::new();
        // x + 0 -> x + 0 (a fresh op each time): never converges
        set.on("arith.addi").named("again").run(|rw, op| {
            let [lhs, rhs] = rw.operands(op)?;
            let ty = rw.module().value(rw.results(op)[0]).ty;
            rw.replace_with(
                op,
                OpSpec::new("arith.addi").operands(&[lhs, rhs]).result(ty),
            )
        });
        let config = GreedyConfig {
            max_applications: 25,
            ..GreedyConfig::default()
        };
        let mut m = PassManager::new();
        m.add(PatternPass::new("loop", set).with_config(config));
        run(&mut m, &mut built);
        // it ended, and the function still has its add
        assert!(built.text().contains("arith.addi"), "{}", built.text());
    }

    #[test]
    #[cfg_attr(not(debug_assertions), ignore = "a debug assertion")]
    #[should_panic(expected = "decide before you mutate")]
    fn editing_and_then_reporting_no_match_is_caught() {
        let mut built = adds_of_zero(1);
        let mut set = PatternSet::new();
        set.on("arith.addi").named("sloppy").run(|rw, op| {
            rw.create_before(op, OpSpec::new("test.noop"));
            no_match()
        });
        let mut m = PassManager::new();
        m.add(PatternPass::new("bad", set));
        run(&mut m, &mut built);
    }

    #[test]
    fn modify_changes_operands_and_attributes_in_place() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f")
            .arg("x", i32)
            .arg("y", i32)
            .returns(&[i32])
            .define(|b, a| b.addi(a[0], a[0]));
        let mut built = b.finish().expect("builds");
        let mut set = PatternSet::new();
        set.on("arith.addi")
            .filter(|m, op| m.operand(op, 1) == m.operand(op, 0))
            .run(|rw, op| {
                // the second argument of the function holding the op
                let block = rw.module().op(op).parent;
                let y = rw.module().block(block).args[1];
                rw.modify(op, |m| m.set_operand(1, y))
            });
        let mut m = PassManager::new();
        m.add(PatternPass::new("modify", set));
        run(&mut m, &mut built);
        assert!(
            built.text().contains("arith.addi %x, %y"),
            "{}",
            built.text()
        );
    }

    #[test]
    fn float_constants_are_read_as_floats() {
        let mut b = Builder::new();
        let f32 = b.f32();
        b.func("f").arg("x", f32).returns(&[f32]).define(|b, a| {
            let (one, half, neg) = (
                b.const_float(f32, 1.0),
                b.const_float(f32, 0.5),
                b.const_float(f32, -2.25),
            );
            let y = b.mulf(a[0], one);
            let z = b.mulf(y, half);
            b.mulf(z, neg)
        });
        let mut built = b.finish().expect("builds");

        // read them: 1.0, 0.5 and -2.25, and a float constant is not an integer one
        let read = std::sync::Mutex::new(Vec::new());
        let read = Arc::new(read);
        let seen = read.clone();
        let mut set = PatternSet::new();
        set.on("arith.mulf").named("x*1.0").run(move |rw, op| {
            let [lhs, rhs] = rw.operands(op)?;
            seen.lock()
                .unwrap()
                .push((rw.const_float(rhs), rw.const_int(rhs)));
            if rw.const_float(rhs)? != 1.0 {
                return no_match();
            }
            rw.replace(op, &[lhs])
        });
        let mut m = PassManager::new();
        m.add(PatternPass::new("canonicalize", set));
        run(&mut m, &mut built);

        let text = built.text();
        assert!(
            !text.contains("%y") && text.matches("arith.mulf").count() == 2,
            "only x * 1.0 folded: {text}"
        );
        let mut values: Vec<f64> = read
            .lock()
            .unwrap()
            .iter()
            .filter_map(|(f, _)| *f)
            .collect();
        values.sort_by(f64::total_cmp);
        values.dedup();
        assert_eq!(values, [-2.25, 0.5, 1.0]);
        assert!(
            read.lock().unwrap().iter().all(|(_, i)| i.is_none()),
            "not integers"
        );
    }
}
