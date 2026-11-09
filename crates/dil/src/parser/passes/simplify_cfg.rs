//! `simplify-cfg`: blocks and branches that say nothing are removed.
//!
//! Over each function body, until nothing changes:
//!
//! - a `cf.cond_br` on a constant, or with the same target and arguments both ways, is a `cf.br`;
//! - a block no branch leads to goes (with what it holds);
//! - a block that only branches on (`^b: cf.br ^c(%x)`, no arguments of its own) is skipped: what
//!   branched to it branches to `^c`;
//! - a block that is entered by one branch only, from a block that ends in that `cf.br`, is merged
//!   into it: its arguments become what the branch passed, and its ops follow the ones before.
//!
//! The entry block never goes and is never merged into another.

use ahash::{AHashMap, AHashSet};

use crate::parser::{
    ir::{
        context::Context,
        ids::{BlockId, OpId, RegionId, ValueId},
        module::Module,
        op::RegionKind,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place, ShardFactory},
    rewrite::Matchers,
};

#[derive(Clone, Copy, Default)]
pub struct SimplifyCfgPass;

/// Rounds over a region: a merge can make another possible.
const MAX_ROUNDS: usize = 64;

impl Pass for SimplifyCfgPass {
    fn name(&self) -> &'static str {
        "simplify-cfg"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn shard_factory(&mut self, _module: &Module) -> Option<ShardFactory> {
        Some(std::sync::Arc::new(|| Box::new(SimplifyCfgPass)))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let regions: Vec<RegionId> = {
            let module = cx.module();
            ops_under(module, target)
                .into_iter()
                .flat_map(|op| module.op(op).regions.iter().copied().collect::<Vec<_>>())
                .filter(|&r| {
                    matches!(
                        module.region(r).kind,
                        RegionKind::SsaCfg | RegionKind::Callable
                    ) && module.region(r).blocks.len() > 0
                })
                .collect()
        };
        // most regions are one block with nothing to do: look before making an editor
        let ctx = cx.ctx_shared();
        if !regions.iter().any(|&r| worth_a_look(cx.module(), r)) {
            return Ok(());
        }
        let mut ed = cx.edit()?;
        let mut changes = 0u64;
        for region in regions {
            for _ in 0..MAX_ROUNDS {
                let did = fold_branches(&mut ed, ctx, region)
                    | remove_unreachable(&mut ed, region)
                    | skip_forwarding(&mut ed, region)
                    | merge_chains(&mut ed, region);
                if !did {
                    break;
                }
                changes += 1;
            }
        }
        cx.stat("rounds", changes);
        Ok(())
    }
}

/// Whether the region has more than one block, or a conditional branch to fold.
fn worth_a_look(module: &Module, region: RegionId) -> bool {
    let blocks = &module.region(region).blocks;
    blocks.len() > 1
        || blocks.first().is_some_and(|&b| {
            let tail = module.block_tail(b);
            tail.is_valid() && module.get_string(module.op(tail).name) == "cf.cond_br"
        })
}

fn name(module: &Module, op: OpId) -> &str {
    module.get_string(module.op(op).name)
}

fn args_of(module: &Module, op: OpId, succ: usize) -> Vec<ValueId> {
    module.op(op).successors[succ]
        .args
        .iter()
        .map(|u| u.value)
        .collect()
}

/// The branches to each block: the op and which of its successors.
fn predecessors(module: &Module, region: RegionId) -> AHashMap<BlockId, Vec<(OpId, usize)>> {
    let mut into: AHashMap<BlockId, Vec<(OpId, usize)>> = AHashMap::new();
    for &b in &module.region(region).blocks {
        let tail = module.block_tail(b);
        if tail.is_valid() {
            for (i, s) in module.op(tail).successors.iter().enumerate() {
                into.entry(s.block).or_default().push((tail, i));
            }
        }
    }
    into
}

/// `cf.cond_br` on a constant, or with one target and one list of arguments, is `cf.br`.
fn fold_branches(ed: &mut Editor<'_>, ctx: &Context, region: RegionId) -> bool {
    let mut did = false;
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    for b in blocks {
        let tail = ed.module().block_tail(b);
        if !tail.is_valid() || name(ed.module(), tail) != "cf.cond_br" {
            continue;
        }
        let module = ed.module();
        if module.op(tail).successors.len() != 2 || module.op(tail).operands.is_empty() {
            continue;
        }
        let cond = module.op(tail).operands[0].value;
        let m = Matchers::new(module, ctx);
        let taken = match m.const_bool(cond) {
            Some(true) => Some(0),
            Some(false) => Some(1),
            None => {
                let (a, c) = (
                    &module.op(tail).successors[0],
                    &module.op(tail).successors[1],
                );
                let same = a.block == c.block
                    && a.args.len() == c.args.len()
                    && a.args.iter().zip(&c.args).all(|(x, y)| x.value == y.value);
                same.then_some(0)
            }
        };
        let Some(which) = taken else { continue };
        let (target, args) = (
            module.op(tail).successors[which].block,
            args_of(module, tail, which),
        );
        ed.create_op_at(
            ctx,
            Place::Before(tail),
            "cf.br",
            &[],
            &[],
            &[],
            &[(target, &args)],
        );
        ed.erase_op(tail);
        did = true;
    }
    did
}

/// Erases the blocks that cannot be reached from the first one.
fn remove_unreachable(ed: &mut Editor<'_>, region: RegionId) -> bool {
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    let Some(&entry) = blocks.first() else {
        return false;
    };
    let mut seen: AHashSet<BlockId> = AHashSet::new();
    let mut work = vec![entry];
    while let Some(b) = work.pop() {
        if !seen.insert(b) {
            continue;
        }
        let tail = ed.module().block_tail(b);
        if tail.is_valid() {
            work.extend(ed.module().op(tail).successors.iter().map(|s| s.block));
        }
    }
    let dead: Vec<BlockId> = blocks
        .iter()
        .copied()
        .filter(|b| !seen.contains(b))
        .collect();
    if dead.is_empty() {
        return false;
    }
    // terminators first: they hold the uses of block arguments and of values from other dead blocks
    for &b in &dead {
        let tail = ed.module().block_tail(b);
        if tail.is_valid() {
            ed.erase_op(tail);
        }
    }
    // then the ops nothing uses, until none is left
    loop {
        let mut erased = false;
        for &b in &dead {
            let ops: Vec<OpId> = ed.module().block_ops(b).collect();
            for op in ops.into_iter().rev() {
                let unused = ed
                    .module()
                    .op(op)
                    .results
                    .iter()
                    .all(|(r, _)| !ed.uses().has_uses(*r));
                if unused {
                    ed.erase_op(op);
                    erased = true;
                }
            }
        }
        if !erased {
            break;
        }
    }
    let mut did = false;
    for b in dead {
        let empty = !ed.module().block(b).head.is_valid();
        let args_free = ed
            .module()
            .block(b)
            .args
            .iter()
            .all(|a| !ed.uses().has_uses(*a));
        if empty && args_free {
            ed.erase_block(b);
            did = true;
        }
    }
    did
}

/// A block of one `cf.br` and no arguments is skipped by what branches to it.
fn skip_forwarding(ed: &mut Editor<'_>, region: RegionId) -> bool {
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    let mut did = false;
    for &b in blocks.iter().skip(1) {
        let module = ed.module();
        let (head, tail) = (module.block(b).head, module.block(b).tail);
        if !head.is_valid()
            || head != tail
            || name(module, head) != "cf.br"
            || !module.block(b).args.is_empty()
        {
            continue;
        }
        let (next, args) = (
            module.op(head).successors[0].block,
            args_of(module, head, 0),
        );
        if next == b {
            continue;
        }
        let into = predecessors(module, region);
        for (op, i) in into.get(&b).cloned().unwrap_or_default() {
            if op == head {
                continue;
            }
            ed.retarget_successor(op, i, next, &args);
            did = true;
        }
    }
    did
}

/// A block entered by one `cf.br` only is part of the block that ends in it.
fn merge_chains(ed: &mut Editor<'_>, region: RegionId) -> bool {
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    for &b in blocks.iter().skip(1) {
        let into = predecessors(ed.module(), region);
        let edges = into.get(&b).cloned().unwrap_or_default();
        let [(branch, 0)] = edges.as_slice() else {
            continue;
        };
        let branch = *branch;
        let module = ed.module();
        let from = module.op(branch).parent;
        if name(module, branch) != "cf.br" || from == b || module.op(branch).successors.len() != 1 {
            continue;
        }
        let args = args_of(module, branch, 0);
        let params: Vec<ValueId> = module.block(b).args.to_vec();
        if params.len() != args.len() {
            continue;
        }
        for (&param, &value) in params.iter().zip(&args) {
            ed.replace_all_uses(param, value);
        }
        let ops: Vec<OpId> = ed.module().block_ops(b).collect();
        for op in ops {
            ed.move_before(op, branch);
        }
        ed.erase_op(branch);
        ed.erase_block(b);
        return true;
    }
    false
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
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    const CHECKED: &str = "simplify-cfg, verify-structure, verify-types";

    #[test]
    fn an_identity_is_folded_for_any_integer_and_for_index() {
        let src = "func.func @f(%x: i32, %i: index) -> index {\n %z = arith.constant 0 : i32\n %o = arith.constant 1 : index\n %zi = arith.constant 0 : index\n \
            %a = arith.addi %x, %z : i32\n %b = arith.muli %i, %o : index\n %c = arith.addi %zi, %b : index\n %d = arith.muli %a, %z : i32\n %e = arith.shli %c, %zi : index\n func.return %e : index\n}";
        let text = after(src, "simplify, verify-structure, verify-types");
        // x + 0, i * 1, 0 + i, (x*0 is 0, unused), i << 0: all gone
        assert!(
            !text.contains("arith.addi")
                && !text.contains("arith.muli")
                && !text.contains("arith.shli"),
            "{text}"
        );
        assert!(text.contains("func.return %i : index"), "{text}");
    }

    #[test]
    fn a_chain_of_blocks_is_one_block() {
        let src = "func.func @f(%x: i32) -> i32 {\n cf.br ^a(%x : i32)\n^a(%y: i32):\n %z = arith.addi %y, %y : i32\n cf.br ^b(%z : i32)\n^b(%w: i32):\n func.return %w : i32\n}";
        let text = after(src, CHECKED);
        assert!(
            !text.contains("cf.br") && !text.contains("^a") && !text.contains("^b"),
            "{text}"
        );
        assert!(text.contains("arith.addi %x, %x"), "{text}");
    }

    #[test]
    fn a_constant_condition_takes_one_way_and_the_other_block_goes() {
        let src = "func.func @f(%x: i32) -> i32 {\n %t = arith.constant true\n cf.cond_br %t, ^yes, ^no\n^yes:\n func.return %x : i32\n^no:\n %z = arith.addi %x, %x : i32\n func.return %z : i32\n}";
        let text = after(src, CHECKED);
        assert!(
            !text.contains("cond_br") && !text.contains("^no") && !text.contains("arith.addi"),
            "{text}"
        );
    }

    #[test]
    fn a_block_that_only_branches_on_is_skipped() {
        let src = "func.func @f(%c: i1, %x: i32, %y: i32) -> i32 {\n cf.cond_br %c, ^hop, ^other\n^hop:\n cf.br ^end(%x : i32)\n^other:\n cf.br ^end(%y : i32)\n^end(%r: i32):\n func.return %r : i32\n}";
        let text = after(src, CHECKED);
        assert!(!text.contains("^hop") && !text.contains("^other"), "{text}");
        assert!(text.contains("cf.cond_br %c, ^end(%x"), "{text}");
    }

    #[test]
    fn a_loop_keeps_its_shape() {
        let src = "func.func @f(%n: i32) -> i32 {\n %z = arith.constant 0 : i32\n cf.br ^head(%z : i32)\n^head(%i: i32):\n %go = arith.cmpi slt, %i, %n : i32\n cf.cond_br %go, ^body, ^done\n^body:\n %one = arith.constant 1 : i32\n %next = arith.addi %i, %one : i32\n cf.br ^head(%next : i32)\n^done:\n func.return %i : i32\n}";
        let text = after(src, CHECKED);
        // the entry is merged into nothing and the header keeps its two ways in
        assert!(
            text.contains("^head") && text.matches("cf.cond_br").count() == 1,
            "{text}"
        );
    }

    #[test]
    fn a_block_nothing_leads_to_goes_with_what_it_holds() {
        let src = "func.func @f(%x: i32) -> i32 {\n func.return %x : i32\n^dead(%y: i32):\n %z = arith.addi %y, %y : i32\n cf.br ^dead(%z : i32)\n}";
        let text = after(src, CHECKED);
        assert!(
            !text.contains("^dead") && !text.contains("arith.addi"),
            "{text}"
        );
    }

    #[test]
    fn the_lowered_chain_of_a_call_is_tidied() {
        let src = "func.func @leaf(%x: i32) -> i32 attributes {inline} {\n %y = arith.addi %x, %x : i32\n func.return %y : i32\n}\n\
            func.func @main(%a: i32) -> i32 {\n %b = func.call @leaf(%a) : (i32) -> i32\n func.return %b : i32\n}";
        let text = after(src, "inline, simplify-cfg, verify-structure, verify-types");
        let main = &text[text.find("@main").unwrap()..];
        assert!(
            !main.contains("cf.br") && !main.contains("func.call"),
            "{text}"
        );
    }
}
