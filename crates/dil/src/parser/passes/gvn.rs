//! `gvn`: global value numbering. Two values that must be equal are one value, whichever way they were written.
//!
//! It does what `cse` does (a pure op equal to one above it, in its block or in a block that dominates it, is that
//! op) and finds the equalities `cse` cannot see:
//!
//! * **Identities.** What the dialect of an op says is a no-op (`IrDialect::identity`): `arith` says `x + 0`, `x * 1`,
//!   `x & x` and `select %c, %x, %x` are `x`, for integers (floats keep their `-0` and NaN). The pass knows no op names.
//! * **Trivial block arguments.** An argument that every branch into its block fills with one value (or with itself,
//!   round a loop) is that value, and the argument goes.
//!
//! Blocks are visited in reverse post order, so what dominates an op has been numbered before it, and the two
//! rules feed each other: a merge can make a block argument trivial, which can make two ops equal. The pass runs
//! them until nothing changes.

use ahash::{AHashMap, AHashSet};

use crate::parser::{
    analysis::DominanceInfo,
    ir::{
        context::Context,
        dialect::reg::ArcDialect,
        flags::OpFlags,
        ids::{BlockId, OpId, RegionId, ValueId},
        module::Module,
        op::RegionKind,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult},
    rewrite::Matchers,
};

use super::cse::{Key, key_of, merge};

#[derive(Clone, Copy, Default)]
pub struct GvnPass;

/// The most rounds of identities, merges and block arguments over one region.
const ROUNDS: usize = 8;

impl Pass for GvnPass {
    fn name(&self) -> &'static str {
        "gvn"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let regions: Vec<_> = {
            let module = cx.module();
            ops_under(module, target)
                .into_iter()
                .flat_map(|op| module.op(op).regions.iter().copied().collect::<Vec<_>>())
                .filter(|&r| matches!(module.region(r).kind, RegionKind::SsaCfg | RegionKind::Callable))
                .collect()
        };
        let mut ed = cx.edit()?;
        let (mut merged, mut simplified, mut arguments) = (0u64, 0u64, 0u64);
        for r in regions {
            let dom = DominanceInfo::default();
            for _ in 0..ROUNDS {
                let before = (merged, simplified, arguments);
                arguments += trivial_arguments(&mut ed, &dom, r);
                let (m, s) = number(&mut ed, ctx, &dom, r);
                merged += m;
                simplified += s;
                if (merged, simplified, arguments) == before {
                    break;
                }
            }
        }
        drop(ed);
        cx.stat("merged", merged);
        cx.stat("simplified", simplified);
        cx.stat("arguments", arguments);
        Ok(())
    }
}

/// The blocks reachable from the entry, each after the blocks it can be reached from (back edges aside).
fn reverse_post_order(module: &Module, region: RegionId) -> Vec<BlockId> {
    let Some(&entry) = module.region(region).blocks.first() else { return Vec::new() };
    let mut seen: AHashSet<BlockId> = AHashSet::new();
    let mut post = Vec::new();
    // each block with the next of its successors to visit
    let mut stack = vec![(entry, 0usize)];
    seen.insert(entry);
    while let Some(top) = stack.last_mut() {
        let block = top.0;
        let tail = module.block_tail(block);
        let successor = if tail.is_valid() { module.op(tail).successors.get(top.1).map(|s| s.block) } else { None };
        match successor {
            Some(s) => {
                top.1 += 1;
                if seen.insert(s) {
                    stack.push((s, 0));
                }
            }
            None => {
                post.push(block);
                stack.pop();
            }
        }
    }
    post.reverse();
    post
}

/// Numbers the ops of `region` in reverse post order. Returns how many ops were merged into an equal one and how
/// many were an identity.
fn number(ed: &mut Editor<'_>, ctx: &Context, dom: &DominanceInfo, region: RegionId) -> (u64, u64) {
    let (mut merged, mut simplified) = (0, 0);
    // the ops kept for each expression: none dominates another
    let mut seen: AHashMap<Key, Vec<OpId>> = AHashMap::new();
    // the dialect of each op met, resolved once
    let mut dialects: AHashMap<crate::parser::ir::dialect::reg::DialectId, Option<ArcDialect>> = AHashMap::new();
    for block in reverse_post_order(ed.module(), region) {
        let ops: Vec<OpId> = ed.module().block_ops(block).collect();
        for op in ops {
            let data = ed.module().op(op);
            let pure = data.flags.contains(OpFlags::PURE) && !data.flags.has_side_effects() && data.regions.is_empty() && data.results.len() == 1;
            if pure {
                let dialect = dialects.entry(ed.module().op(op).dialect).or_insert_with(|| ed.module().resolve_dialect(ctx, ed.module().op(op).dialect)).clone();
                if let Some(value) = dialect.and_then(|d| d.identity(&Matchers::new(ed.module(), ctx), op)) {
                    let result = ed.module().op(op).results[0].0;
                    ed.replace_all_uses(result, value);
                    ed.erase_op(op);
                    simplified += 1;
                    continue;
                }
            }
            let Some(key) = key_of(ed.module(), op) else { continue };
            let kept = seen.entry(key).or_default();
            match kept.iter().copied().find(|&k| dom.properly_dominates(ed.module(), k, op)) {
                Some(earlier) => {
                    merge(ed, op, earlier);
                    merged += 1;
                }
                None => kept.push(op),
            }
        }
    }
    (merged, simplified)
}

/// Removes every block argument that all the branches into its block fill with one value. Returns how many went.
fn trivial_arguments(ed: &mut Editor<'_>, dom: &DominanceInfo, region: RegionId) -> u64 {
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    // the branches into each block (not the entry: its arguments are the caller's)
    let mut into: AHashMap<BlockId, Vec<(OpId, usize)>> = AHashMap::new();
    for &block in &blocks {
        let tail = ed.module().block_tail(block);
        if !tail.is_valid() {
            continue;
        }
        for (i, s) in ed.module().op(tail).successors.iter().enumerate() {
            into.entry(s.block).or_default().push((tail, i));
        }
    }
    let mut removed = 0;
    for &block in blocks.iter().skip(1) {
        let Some(branches) = into.get(&block) else { continue };
        let tail = ed.module().block_tail(block);
        if !tail.is_valid() {
            continue;
        }
        let count = ed.module().block(block).args.len();
        for index in (0..count).rev() {
            let arg = ed.module().block(block).args[index];
            let mut only: Option<ValueId> = None;
            let mut trivial = true;
            for &(branch, succ) in branches {
                let Some(incoming) = ed.module().op(branch).successors[succ].args.get(index).map(|u| u.value) else {
                    trivial = false;
                    break;
                };
                if incoming == arg {
                    continue;
                }
                match only {
                    None => only = Some(incoming),
                    Some(v) if v == incoming => {}
                    Some(_) => {
                        trivial = false;
                        break;
                    }
                }
            }
            let Some(value) = only.filter(|_| trivial) else { continue };
            if !dom.value_dominates(ed.module(), value, tail) {
                continue;
            }
            ed.replace_all_uses(arg, value);
            ed.remove_block_arg(block, index, branches);
            removed += 1;
        }
    }
    removed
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
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    const CHECKS: &str = "gvn, verify-structure, verify-types";

    #[test]
    fn an_identity_is_the_value_it_leaves_alone() {
        let text = after(
            "func.func @f(%a: i32) -> i32 {\n %z = arith.constant 0 : i32\n %o = arith.constant 1 : i32\n %x = arith.addi %a, %z : i32\n %y = arith.muli %x, %o : i32\n %w = arith.andi %y, %y : i32\n func.return %w : i32\n}",
            CHECKS,
        );
        assert!(!text.contains("arith.addi") && !text.contains("arith.muli") && !text.contains("arith.andi"), "{text}");
        assert!(text.contains("func.return %a"), "{text}");
    }

    #[test]
    fn an_identity_that_makes_two_ops_equal_merges_them() {
        // %x is %a, so both sums are %a + %b
        let text = after(
            "func.func @f(%a: i32, %b: i32) -> i32 {\n %z = arith.constant 0 : i32\n %x = arith.addi %a, %z : i32\n %s = arith.addi %x, %b : i32\n %t = arith.addi %a, %b : i32\n %r = arith.muli %s, %t : i32\n func.return %r : i32\n}",
            CHECKS,
        );
        assert_eq!(text.matches("arith.addi").count(), 1, "{text}");
    }

    #[test]
    fn floats_keep_their_identities() {
        let text = after("func.func @f(%a: f32) -> f32 {\n %z = arith.constant 0.0 : f32\n %x = arith.addf %a, %z : f32\n func.return %x : f32\n}", CHECKS);
        assert!(text.contains("arith.addf"), "{text}");
    }

    #[test]
    fn a_block_argument_every_branch_fills_with_one_value_is_that_value() {
        let text = after(
            "func.func @f(%c: i1, %a: i32) -> i32 {\n cf.cond_br %c, ^t, ^e\n^t:\n cf.br ^j(%a)\n^e:\n cf.br ^j(%a)\n^j(%r: i32):\n %s = arith.addi %r, %r : i32\n func.return %s : i32\n}",
            CHECKS,
        );
        assert!(text.contains("arith.addi %a, %a"), "{text}");
    }

    #[test]
    fn a_loop_carried_value_that_never_changes_is_its_start() {
        let text = after(
            "func.func @f(%n: index, %a: i32) -> i32 {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n cf.br ^h(%c0, %a)\n^h(%i: index, %x: i32):\n %go = arith.cmpi slt, %i, %n : index\n \
             cf.cond_br %go, ^b, ^x\n^b:\n %j = arith.addi %i, %c1 : index\n cf.br ^h(%j, %x)\n^x:\n func.return %x : i32\n}",
            CHECKS,
        );
        assert!(text.contains("func.return %a"), "{text}");
    }

    #[test]
    fn a_block_argument_that_differs_stays() {
        let text = after(
            "func.func @f(%c: i1, %a: i32, %b: i32) -> i32 {\n cf.cond_br %c, ^t, ^e\n^t:\n cf.br ^j(%a)\n^e:\n cf.br ^j(%b)\n^j(%r: i32):\n func.return %r : i32\n}",
            CHECKS,
        );
        assert!(text.contains("(%r"), "{text}");
    }

    #[test]
    fn effects_are_left_alone() {
        let text = after("func.func @f(%m: memref<4xi32>, %i: index) -> i32 {\n %a = memref.load %m[%i] : memref<4xi32>\n %b = memref.load %m[%i] : memref<4xi32>\n %r = arith.addi %a, %b : i32\n func.return %r : i32\n}", CHECKS);
        assert_eq!(text.matches("memref.load").count(), 2, "{text}");
    }
}
