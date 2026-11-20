//! `hoist-common`: an op that every successor of a branch computes, the same way, is computed in the block that branches.
//!
//! When `^a` and `^b` both start with `%t = arith.addi %x, %y`, one copy before the branch does for both: there is less code, each path runs one op as it did, and what
//! the two blocks computed is now above them for the rules of the graph (and `gvn`) to see. Only an op that cannot be told apart by where it runs moves: pure, no memory,
//! no regions, reading only what is there above the branch. A successor must have no other way into it, or the op would not be above everything that reaches it.

use ahash::{AHashMap, AHashSet};

use crate::parser::{
    ir::{
        flags::OpFlags,
        ids::{BlockId, OpId, RegionId, ValueId},
        module::Module,
        op::RegionKind,
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassFailure, PassResult},
};

#[derive(Debug, Default)]
pub struct HoistPass;

impl Pass for HoistPass {
    fn name(&self) -> &'static str {
        "hoist-common"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        self.run_counting(cx, target).map(|_| ())
    }
}

impl HoistPass {
    /// [`Pass::run`], and how many ops it hoisted (not counting the copies it removed).
    pub fn run_counting(&mut self, cx: &mut PassCx<'_>, target: OpId) -> Result<u64, PassFailure> {
        let regions: Vec<RegionId> = {
            let module = cx.module();
            ops_under(module, target)
                .into_iter()
                .flat_map(|op| module.op(op).regions.iter().copied().collect::<Vec<_>>())
                .filter(|&r| matches!(module.region(r).kind, RegionKind::SsaCfg | RegionKind::Callable))
                .collect()
        };
        let mut ed = cx.edit()?;
        let mut hoisted = 0;
        for region in regions {
            // what one hoist makes possible (the user of what moved is now the same in each successor) is found by going on until none is
            loop {
                let n = hoist_region(&mut ed, region);
                hoisted += n;
                if n == 0 {
                    break;
                }
            }
        }
        drop(ed);
        cx.stat("hoisted", hoisted);
        Ok(hoisted)
    }
}

/// Whether the op can be run in another place with the same result: pure, no memory, no regions, and not a terminator.
fn movable(module: &Module, op: OpId) -> bool {
    let data = module.op(op);
    data.flags.contains(OpFlags::PURE)
        && !data.flags.has_side_effects()
        && !data.flags.may_access_memory()
        && !data.flags.intersects(OpFlags::TERMINATOR | OpFlags::BRANCH)
        && data.regions.is_empty()
        && data.successors.is_empty()
        && !data.results.is_empty()
}

/// Whether two ops are the same computation: the same op on the same values, with the same attributes, making the same types.
fn same(module: &Module, a: OpId, b: OpId) -> bool {
    let (x, y) = (module.op(a), module.op(b));
    x.name == y.name
        && x.attrs == y.attrs
        && x.operands.len() == y.operands.len()
        && x.operands.iter().zip(y.operands.iter()).all(|(p, q)| p.value == q.value)
        && x.results.len() == y.results.len()
        && x.results.iter().zip(y.results.iter()).all(|(p, q)| module.value(p.0).ty == module.value(q.0).ty)
}

/// One round over a region: hoists what it can. Returns how many ops moved.
fn hoist_region(ed: &mut Editor<'_>, region: RegionId) -> u64 {
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    // how many ways lead into each block
    let mut ways: AHashMap<BlockId, usize> = AHashMap::new();
    for &block in &blocks {
        let tail = ed.module().block_tail(block);
        if tail.is_valid() {
            for s in ed.module().op(tail).successors.iter() {
                *ways.entry(s.block).or_default() += 1;
            }
        }
    }
    let mut moved = 0;
    for &block in &blocks {
        let tail = ed.module().block_tail(block);
        if !tail.is_valid() {
            continue;
        }
        let successors: Vec<BlockId> = ed.module().op(tail).successors.iter().map(|s| s.block).collect();
        let distinct: AHashSet<BlockId> = successors.iter().copied().collect();
        // two or more blocks that are only entered from here (and this block is not one of them: a loop)
        if successors.len() < 2
            || distinct.len() != successors.len()
            || distinct.contains(&block)
            || successors.iter().any(|s| ways.get(s) != Some(&1) || Some(s) == blocks.first())
        {
            continue;
        }
        let first = successors[0];
        // what the first successor makes: its arguments and the results of its ops, which nothing above it reads
        let mut inside: AHashSet<ValueId> = ed.module().block(first).args.iter().copied().collect();
        let first_ops: Vec<OpId> = ed.module().block_ops(first).collect();
        for &op in &first_ops {
            inside.extend(ed.module().op(op).results.iter().map(|r| r.0));
        }
        for op in first_ops {
            if !movable(ed.module(), op) {
                continue;
            }
            // reads only what is there above the branch
            let reads_inside = ed.module().op(op).operands.iter().any(|u| {
                inside.contains(&u.value)
                    || matches!(ed.module().value(u.value).def, ValueDef::BlockArg { block: b, .. } if b == first)
            });
            if reads_inside {
                continue;
            }
            // the same op in every other successor, each used once
            let mut twins: Vec<OpId> = Vec::new();
            for &other in &successors[1..] {
                let found = ed.module().block_ops(other).find(|&candidate| movable(ed.module(), candidate) && same(ed.module(), op, candidate));
                match found {
                    Some(t) => twins.push(t),
                    None => break,
                }
            }
            if twins.len() + 1 != successors.len() {
                continue;
            }
            ed.move_before(op, tail);
            let results: Vec<ValueId> = ed.module().op(op).results.iter().map(|r| r.0).collect();
            for twin in twins {
                let theirs: Vec<ValueId> = ed.module().op(twin).results.iter().map(|r| r.0).collect();
                for (from, &to) in theirs.iter().zip(&results) {
                    ed.replace_all_uses(*from, to);
                }
                ed.erase_op(twin);
            }
            moved += 1;
        }
    }
    moved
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
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse(passes, &registry).expect("a known pipeline")).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    fn exec(src: &str, args: &[i128]) -> Result<i64, String> {
        let vm = crate::vm::Vm::new();
        vm.set_leak_report(false);
        vm.add_source(src)?;
        let args: Vec<crate::vm::Value> = args.iter().map(|&a| crate::vm::Value::Int(a as _)).collect();
        match vm.call("f", &args)? {
            crate::vm::Value::Int(v) => Ok(i64::from(v as i32)),
            other => Err(format!("{other:?}")),
        }
    }

    const RUN: &str = "hoist-common, verify-structure, verify-types";

    #[test]
    fn an_op_both_successors_compute_is_computed_above_them() {
        let src = "func.func @f(%x: i32, %y: i32, %c: i1) -> i32 {\n cf.cond_br %c, ^a, ^b\n^a:\n %t = arith.addi %x, %y : i32\n %u = arith.muli %t, %t : i32\n func.return %u : i32\n\
            ^b:\n %t2 = arith.addi %x, %y : i32\n %v = arith.subi %t2, %y : i32\n func.return %v : i32\n}";
        let text = after(src, RUN);
        assert_eq!(text.matches("arith.addi").count(), 1, "{text}");
        // above the branch, not in a successor
        assert!(text.find("arith.addi").unwrap() < text.find("cf.cond_br").unwrap(), "{text}");
        for (x, y, c) in [(3, 4, 1), (3, 4, 0), (-7, 100, 1), (i32::MAX as i128, 1, 0)] {
            assert_eq!(exec(src, &[x, y, c]), exec(&text, &[x, y, c]), "{x} {y} {c}");
        }
    }

    #[test]
    fn what_only_one_successor_computes_or_reads_from_inside_or_touches_memory_stays() {
        // only one of the two
        let one = "func.func @f(%x: i32, %y: i32, %c: i1) -> i32 {\n cf.cond_br %c, ^a, ^b\n^a:\n %t = arith.addi %x, %y : i32\n func.return %t : i32\n^b:\n func.return %x : i32\n}";
        assert_eq!(after(one, RUN).matches("arith.addi").count(), 1);
        assert!(after(one, RUN).find("arith.addi").unwrap() > after(one, RUN).find("cf.cond_br").unwrap());
        // the second reads what the first made: only the first goes up (and then the second is the same in both)
        let chain = "func.func @f(%x: i32, %y: i32, %c: i1) -> i32 {\n cf.cond_br %c, ^a, ^b\n^a:\n %t = arith.addi %x, %y : i32\n %u = arith.muli %t, %t : i32\n func.return %u : i32\n\
            ^b:\n %t2 = arith.addi %x, %y : i32\n %w = arith.muli %t2, %t2 : i32\n func.return %w : i32\n}";
        let text = after(chain, RUN);
        assert_eq!(text.matches("arith.addi").count(), 1, "{text}");
        assert_eq!(text.matches("arith.muli").count(), 1, "both ops go up, one after the other: {text}");
        // a block that something else enters is not above everything that reaches it
        let join = "func.func @f(%x: i32, %y: i32, %c: i1) -> i32 {\n cf.cond_br %c, ^a, ^b\n^a:\n %t = arith.addi %x, %y : i32\n cf.br ^m(%t : i32)\n^b:\n %t2 = arith.addi %x, %y : i32\n cf.br ^m(%t2 : i32)\n^m(%r: i32):\n func.return %r : i32\n}";
        assert_eq!(after(join, RUN).matches("arith.addi").count(), 1);
    }
}
