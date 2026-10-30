//! `mem2reg`: a stack slot that is only loaded from and stored to becomes SSA values.
//!
//! ```text
//! %m = memref.alloca() : memref<1xi32>             cf.cond_br %c, ^a, ^b
//! ^a:  memref.store %x, %m[%z]   cf.br ^j          ^a:  cf.br ^j(%x)
//! ^b:  memref.store %y, %m[%z]   cf.br ^j     =>   ^b:  cf.br ^j(%y)
//! ^j:  %v = memref.load %m[%z]                     ^j(%v: i32): …
//! ```
//!
//! A slot is promotable when it is a `memref.alloca` of exactly one element (`memref<i32>` or
//! `memref<1xi32>`), and every use is a load or store of it with constant-zero indices (or the
//! final `dealloc`), in the region the `alloca` is in, with the element type. Anything else that
//! touches it (a call, a store of the address, a branch argument) lets it escape, and it stays in
//! memory.
//!
//! The values come from Braun et al., "Simple and Efficient Construction of SSA Form": the value
//! at the start of a block is that of the end of its only predecessor, or a new block argument
//! (a phi) taking the value from each predecessor. The blocks are all known, so the phis are made
//! up front (not as the CFG is built), without recursion, and the ones that take one value however
//! they are entered, alone or in a cycle of phis, are removed before anything is edited. Where no
//! store reaches a load, the load reads a `ub.poison` made where the slot was.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::index::Index;

use crate::parser::{
    ir::{
        context::Context,
        ids::{BlockId, OpId, RegionId, TypeId, ValueId},
        module::Module,
        op::RegionKind,
        types::{Dim, Type},
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult},
    rewrite::Matchers,
};

#[derive(Default)]
pub struct Mem2RegPass;

impl Pass for Mem2RegPass {
    fn name(&self) -> &'static str {
        "mem2reg"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn shard_factory(&mut self, _module: &Module) -> Option<crate::parser::pass::ShardFactory> {
        Some(std::sync::Arc::new(|| Box::new(Mem2RegPass)))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let plans = find_plans(cx.module(), cx.ctx(), target);
        if plans.is_empty() {
            return Ok(());
        }
        let promoted = plans.len() as u64;
        let ctx = cx.ctx_shared();
        let mut editor = cx.edit()?;
        for plan in plans {
            apply(&mut editor, ctx, plan);
        }
        cx.stat("promoted", promoted);
        Ok(())
    }
}

// MARK: Finding the slots

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Val {
    Real(ValueId),
    Phi(usize),
    /// No store reaches here.
    Undef,
}

/// An edge of the CFG into a block: from which block, by which terminator, at which successor.
type Edge = (BlockId, OpId, usize);

struct Phi {
    block: BlockId,
    edges: Vec<Edge>,
    /// One value per edge.
    ops: Vec<Val>,
    replaced: Option<Val>,
}

/// What to do for one slot.
struct Plan {
    alloca: OpId,
    elem: TypeId,
    stores: Vec<OpId>,
    deallocs: Vec<OpId>,
    /// Each load, the value it reads, and where it reads.
    loads: Vec<(OpId, ValueId, Val)>,
    phis: Vec<Phi>,
    /// Loads whose result is stored again: the value they stand for.
    load_value: AHashMap<ValueId, Val>,
}

enum Kind {
    Load(ValueId),
    Store(ValueId),
}

struct Slot {
    alloca: OpId,
    elem: TypeId,
    region: RegionId,
    accesses: Vec<(OpId, Kind)>,
    deallocs: Vec<OpId>,
    escaped: bool,
}

fn find_plans(module: &Module, ctx: &Context, target: OpId) -> Vec<Plan> {
    // most modules have no stack slot: look for one in the arena before walking the tree
    let alloca_name = module.intern_string("memref.alloca");
    if !module.ops.iter().any(|(_, op)| op.name == alloca_name) {
        return Vec::new();
    }
    let ops = ops_under(module, target);
    let mut slots: Vec<Slot> = Vec::new();
    let mut by_value: AHashMap<ValueId, usize> = AHashMap::new();
    for &op in &ops {
        let data = module.op(op);
        if data.name != alloca_name || data.results.len() != 1 || !data.operands.is_empty() {
            continue;
        }
        let result = data.results[0].0;
        let Some(Type::Memref { elem, dims, attrs }) =
            ctx.get_type(module.value(result).ty).cloned()
        else {
            continue;
        };
        let one_element = dims.iter().all(|d| matches!(d, Dim::Fixed(1)));
        if !one_element || attrs.is_valid() || !data.parent.is_valid() {
            continue;
        }
        let region = module.block(data.parent).parent;
        if !matches!(
            module.region(region).kind,
            RegionKind::SsaCfg | RegionKind::Callable
        ) {
            continue;
        }
        by_value.insert(result, slots.len());
        slots.push(Slot {
            alloca: op,
            elem,
            region,
            accesses: Vec::new(),
            deallocs: Vec::new(),
            escaped: false,
        });
    }
    if slots.is_empty() {
        return Vec::new();
    }

    // every use of every slot
    let m = Matchers::new(module, ctx);
    let zero_indices = |op: OpId, from: usize| {
        module.op(op).operands[from..]
            .iter()
            .all(|u| m.const_int(u.value) == Some(0))
    };
    for &op in &ops {
        let data = module.op(op);
        for succ in &data.successors {
            for arg in &succ.args {
                if let Some(&s) = by_value.get(&arg.value) {
                    slots[s].escaped = true;
                }
            }
        }
        for (i, used) in data.operands.iter().enumerate() {
            let Some(&s) = by_value.get(&used.value) else {
                continue;
            };
            let slot = &mut slots[s];
            let in_region =
                data.parent.is_valid() && module.block(data.parent).parent == slot.region;
            match (module.get_string(data.name), i) {
                ("memref.load", 0)
                    if in_region && data.results.len() == 1 && zero_indices(op, 1) =>
                {
                    let r = data.results[0].0;
                    if module.value(r).ty == slot.elem {
                        slot.accesses.push((op, Kind::Load(r)));
                    } else {
                        slot.escaped = true;
                    }
                }
                ("memref.store", 1)
                    if in_region && data.operands.len() >= 2 && zero_indices(op, 2) =>
                {
                    let v = data.operands[0].value;
                    if module.value(v).ty == slot.elem && !by_value.contains_key(&v) {
                        slot.accesses.push((op, Kind::Store(v)));
                    } else {
                        slot.escaped = true;
                    }
                }
                ("memref.dealloc", 0) if in_region => slot.deallocs.push(op),
                _ => slot.escaped = true,
            }
        }
    }

    let mut regions: AHashMap<RegionId, AHashMap<BlockId, Vec<Edge>>> = AHashMap::new();
    let mut plans = Vec::new();
    for slot in slots.into_iter().filter(|s| !s.escaped) {
        let edges = regions
            .entry(slot.region)
            .or_insert_with(|| edges_of(module, slot.region));
        plans.push(plan_slot(module, edges, slot));
    }
    plans
}

/// The edges into each block of `region`.
fn edges_of(module: &Module, region: RegionId) -> AHashMap<BlockId, Vec<Edge>> {
    let mut into: AHashMap<BlockId, Vec<Edge>> = AHashMap::new();
    for &block in &module.region(region).blocks {
        let tail = module.block_tail(block);
        if !tail.is_valid() {
            continue;
        }
        for (i, succ) in module.op(tail).successors.iter().enumerate() {
            into.entry(succ.block).or_default().push((block, tail, i));
        }
    }
    into
}

struct Walk<'a> {
    edges: &'a AHashMap<BlockId, Vec<Edge>>,
    /// The value of the last store of a block.
    last_store: AHashMap<BlockId, Val>,
    start: AHashMap<BlockId, Val>,
    phis: Vec<Phi>,
    /// Phis made and not yet given their values.
    todo: Vec<usize>,
}

impl Walk<'_> {
    fn end(&mut self, block: BlockId) -> Val {
        match self.last_store.get(&block) {
            Some(&v) => v,
            None => self.start(block),
        }
    }

    /// The value of the slot where `block` begins. A block with several predecessors gets a phi,
    /// whose values are found later (`fill`), so this does not recurse.
    fn start(&mut self, block: BlockId) -> Val {
        if let Some(&v) = self.start.get(&block) {
            return v;
        }
        // up the chain of blocks with one predecessor and no store, to what gives the value
        let mut chain = vec![block];
        let mut seen: AHashSet<BlockId> = AHashSet::from([block]);
        let base = loop {
            let cur = *chain.last().expect("the chain is not empty");
            let edges = self.edges.get(&cur).map_or(&[][..], |e| e.as_slice());
            match edges {
                // the entry, or a block nothing reaches
                [] => break Val::Undef,
                [(from, ..)] => {
                    let from = *from;
                    if let Some(&v) = self.last_store.get(&from).or_else(|| self.start.get(&from)) {
                        break v;
                    }
                    if !seen.insert(from) {
                        break Val::Undef; // a loop nothing enters
                    }
                    chain.push(from);
                }
                _ => {
                    let id = self.phis.len();
                    self.phis.push(Phi {
                        block: cur,
                        edges: edges.to_vec(),
                        ops: Vec::new(),
                        replaced: None,
                    });
                    self.todo.push(id);
                    break Val::Phi(id);
                }
            }
        };
        for b in chain {
            self.start.insert(b, base);
        }
        base
    }

    /// Gives every phi made so far, and every one that takes, the value at the end of each
    /// predecessor.
    fn fill(&mut self) {
        while let Some(id) = self.todo.pop() {
            let from: Vec<BlockId> = self.phis[id].edges.iter().map(|e| e.0).collect();
            let ops: Vec<Val> = from.into_iter().map(|b| self.end(b)).collect();
            self.phis[id].ops = ops;
        }
    }
}

fn plan_slot(module: &Module, edges: &AHashMap<BlockId, Vec<Edge>>, slot: Slot) -> Plan {
    // the accesses block by block, in program order
    let blocks: AHashSet<BlockId> = slot
        .accesses
        .iter()
        .map(|(op, _)| module.op(*op).parent)
        .collect();
    let kinds: AHashMap<OpId, &Kind> = slot.accesses.iter().map(|(op, k)| (*op, k)).collect();
    let mut walk = Walk {
        edges,
        last_store: AHashMap::new(),
        start: AHashMap::new(),
        phis: Vec::new(),
        todo: Vec::new(),
    };
    let mut order: Vec<Vec<OpId>> = Vec::new();
    for &block in &blocks {
        let ops: Vec<OpId> = module
            .block_ops(block)
            .filter(|op| kinds.contains_key(op))
            .collect();
        for op in &ops {
            if let Kind::Store(v) = kinds[op] {
                walk.last_store.insert(block, Val::Real(*v));
            }
        }
        order.push(ops);
    }

    let mut loads = Vec::new();
    let mut stores = Vec::new();
    let mut load_value: AHashMap<ValueId, Val> = AHashMap::new();
    for (&block, ops) in blocks.iter().zip(order) {
        let mut current: Option<Val> = None;
        for op in ops {
            match kinds[&op] {
                Kind::Store(v) => {
                    current = Some(Val::Real(*v));
                    stores.push(op);
                }
                Kind::Load(result) => {
                    let value = *current.get_or_insert_with(|| walk.start(block));
                    load_value.insert(*result, value);
                    loads.push((op, *result, value));
                }
            }
        }
    }
    walk.fill();

    let mut plan = Plan {
        alloca: slot.alloca,
        elem: slot.elem,
        stores,
        deallocs: slot.deallocs,
        loads,
        phis: walk.phis,
        load_value,
    };
    remove_redundant_phis(&mut plan);
    plan
}

impl Plan {
    /// What `v` stands for once the loads and the redundant phis are gone.
    fn resolve(&self, mut v: Val) -> Val {
        loop {
            v = match v {
                Val::Phi(i) => match self.phis[i].replaced {
                    Some(w) => w,
                    None => return v,
                },
                Val::Real(x) => match self.load_value.get(&x) {
                    Some(&w) => w,
                    None => return v,
                },
                Val::Undef => return v,
            };
        }
    }
}

/// A group of phis that take one value from outside the group, however it is entered, is that
/// value: each is replaced by it. A group of one is the usual trivial phi (`x = phi(a, x)`); a
/// bigger one is phis that only pass each other's values around (`x = phi(a, y)`, `y = phi(a, x)`).
/// The groups are the strongly connected components of "takes the value of", found with Tarjan's
/// algorithm, sinks first, so what a group takes from is already settled when it is looked at.
fn remove_redundant_phis(plan: &mut Plan) {
    loop {
        let mut changed = false;
        for group in components(plan) {
            let members: AHashSet<usize> = group.iter().copied().collect();
            let mut outside: Vec<Val> = Vec::new();
            for &i in &group {
                for k in 0..plan.phis[i].ops.len() {
                    let v = plan.resolve(plan.phis[i].ops[k]);
                    let inside = matches!(v, Val::Phi(j) if members.contains(&j));
                    if !inside && !outside.contains(&v) {
                        outside.push(v);
                    }
                }
            }
            let replacement = match outside.as_slice() {
                [] => Val::Undef,
                [only] => *only,
                _ => continue,
            };
            for &i in &group {
                plan.phis[i].replaced = Some(replacement);
            }
            changed = true;
        }
        if !changed {
            break;
        }
    }
}

/// The strongly connected components of the phis not yet replaced, sinks first.
fn components(plan: &Plan) -> Vec<Vec<usize>> {
    let n = plan.phis.len();
    let edges_of = |i: usize| -> Vec<usize> {
        plan.phis[i]
            .ops
            .iter()
            .filter_map(|&v| match plan.resolve(v) {
                Val::Phi(j) => Some(j),
                _ => None,
            })
            .collect()
    };
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut next = 0usize;
    for root in 0..n {
        if plan.phis[root].replaced.is_some() || index[root] != usize::MAX {
            continue;
        }
        // (node, its successors, how many were visited)
        let mut call: Vec<(usize, Vec<usize>, usize)> = vec![(root, edges_of(root), 0)];
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root);
        on_stack[root] = true;
        while let Some((node, succ, at)) = call.last_mut() {
            let node = *node;
            if *at < succ.len() {
                let to = succ[*at];
                *at += 1;
                if index[to] == usize::MAX {
                    index[to] = next;
                    low[to] = next;
                    next += 1;
                    stack.push(to);
                    on_stack[to] = true;
                    call.push((to, edges_of(to), 0));
                } else if on_stack[to] {
                    low[node] = low[node].min(index[to]);
                }
            } else {
                call.pop();
                if let Some((parent, ..)) = call.last() {
                    low[*parent] = low[*parent].min(low[node]);
                }
                if low[node] == index[node] {
                    let mut group = Vec::new();
                    loop {
                        let top = stack.pop().expect("the component is on the stack");
                        on_stack[top] = false;
                        group.push(top);
                        if top == node {
                            break;
                        }
                    }
                    out.push(group);
                }
            }
        }
    }
    out
}

// MARK: Editing

fn apply(editor: &mut Editor<'_>, ctx: &Context, mut plan: Plan) {
    // the phis a load reaches, directly or through another phi, get a block argument
    let mut used: AHashSet<usize> = AHashSet::new();
    let mut pending: Vec<usize> = plan
        .loads
        .iter()
        .filter_map(|&(.., v)| match plan.resolve(v) {
            Val::Phi(i) => Some(i),
            _ => None,
        })
        .collect();
    while let Some(i) = pending.pop() {
        if !used.insert(i) {
            continue;
        }
        for k in 0..plan.phis[i].ops.len() {
            if let Val::Phi(j) = plan.resolve(plan.phis[i].ops[k]) {
                pending.push(j);
            }
        }
    }
    let mut order: Vec<usize> = used.iter().copied().collect();
    order.sort_unstable();

    let mut argument: AHashMap<usize, ValueId> = AHashMap::new();
    for &i in &order {
        argument.insert(i, editor.add_block_arg(plan.phis[i].block, plan.elem));
    }
    // a read no store reaches reads a poison value, made where the slot was (which comes before
    // every use of it)
    let mut poison: Option<ValueId> = None;
    let mut value_of = |editor: &mut Editor<'_>, plan: &Plan, v: Val| match plan.resolve(v) {
        Val::Real(x) => x,
        Val::Phi(i) => argument[&i],
        Val::Undef => *poison.get_or_insert_with(|| {
            let op = editor.create_op_before(ctx, plan.alloca, "ub.poison", &[], &[plan.elem], &[]);
            editor.module().op(op).results[0].0
        }),
    };
    for &i in &order {
        for k in 0..plan.phis[i].edges.len() {
            let (_, term, succ) = plan.phis[i].edges[k];
            let value = value_of(editor, &plan, plan.phis[i].ops[k]);
            editor.append_successor_arg(term, succ, value);
        }
    }

    for &store in &plan.stores {
        editor.erase_op(store);
    }
    let loads = std::mem::take(&mut plan.loads);
    for (load, result, v) in loads {
        let value = value_of(editor, &plan, v);
        editor.replace_all_uses(result, value);
        editor.erase_op(load);
    }
    for &dealloc in &plan.deallocs {
        editor.erase_op(dealloc);
    }
    editor.erase_op(plan.alloca);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::{
        parser::{
            ir::{context::Context, module::Module},
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    fn promoted(src: &str) -> (String, String, bool) {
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
        let pipeline = Pipeline::parse(
            "verify-structure, mem2reg, verify-structure, verify-types",
            &registry,
        )
        .expect("known passes");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        (
            text(&c.ctx, &c.module),
            capture
                .take()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" "),
            ok,
        )
    }

    fn text(ctx: &Context, module: &Module) -> String {
        let mut out = String::new();
        crate::parser::ir::dumper::Writer::new(&mut out)
            .write_module(ctx, module)
            .expect("prints");
        out
    }

    const SLOT: &str = " %m = memref.alloca() : memref<1xi32>\n %z = arith.constant 0 : index\n";

    #[test]
    fn a_store_and_a_load_in_one_block_become_the_stored_value() {
        let src = format!(
            "func.func @f(%x: i32) -> i32 {{\n{SLOT} memref.store %x, %m[%z] : memref<1xi32>\n %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        assert!(text.contains("func.return %x : i32"), "{text}");
    }

    #[test]
    fn two_stores_that_meet_become_a_block_argument() {
        let src = format!(
            "func.func @f(%c: i1, %x: i32, %y: i32) -> i32 {{\n{SLOT} cf.cond_br %c, ^a, ^b\n\
             ^a:\n memref.store %x, %m[%z] : memref<1xi32>\n cf.br ^j\n\
             ^b:\n memref.store %y, %m[%z] : memref<1xi32>\n cf.br ^j\n\
             ^j:\n %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        assert!(
            text.contains("cf.br ^bb") || text.contains("cf.br ^j"),
            "{text}"
        );
        assert!(
            text.contains("(%x : i32)") && text.contains("(%y : i32)"),
            "{text}"
        );
    }

    #[test]
    fn a_counter_in_a_loop_becomes_a_loop_carried_argument() {
        let src = format!(
            "func.func @f(%n: i32) -> i32 {{\n{SLOT} %zero = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n\
             memref.store %zero, %m[%z] : memref<1xi32>\n cf.br ^head\n\
             ^head:\n %i = memref.load %m[%z] : memref<1xi32>\n %go = arith.cmpi slt, %i, %n : i32\n cf.cond_br %go, ^body, ^done\n\
             ^body:\n %next = arith.addi %i, %one : i32\n memref.store %next, %m[%z] : memref<1xi32>\n cf.br ^head\n\
             ^done:\n %r = memref.load %m[%z] : memref<1xi32>\n func.return %r : i32\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        // the header takes the counter from the entry and from the back edge
        assert!(
            text.contains("%zero : i32") && text.contains("%next : i32"),
            "{text}"
        );
    }

    #[test]
    fn a_slot_that_is_only_stored_to_disappears() {
        let src = format!(
            "func.func @f(%x: i32) {{\n{SLOT} memref.store %x, %m[%z] : memref<1xi32>\n func.return\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
    }

    #[test]
    fn a_slot_that_escapes_stays_in_memory() {
        let src = format!(
            "func.func private @g(memref<1xi32>)\nfunc.func @f(%x: i32) -> i32 {{\n{SLOT} memref.store %x, %m[%z] : memref<1xi32>\n \
             func.call @g(%m) : (memref<1xi32>) -> ()\n %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}"
        );
        let (text, _, _) = promoted(&src);
        assert!(
            text.contains("memref.alloca") && text.contains("memref.load"),
            "{text}"
        );
    }

    #[test]
    fn a_read_before_any_store_reads_a_poison_value() {
        let src = format!(
            "func.func @f() -> i32 {{\n{SLOT} %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        assert!(text.contains("ub.poison : i32"), "{text}");
    }

    #[test]
    fn a_store_on_one_path_only_meets_poison_on_the_other() {
        let src = format!(
            "func.func @f(%c: i1, %x: i32) -> i32 {{\n{SLOT} cf.cond_br %c, ^a, ^j\n\
             ^a:\n memref.store %x, %m[%z] : memref<1xi32>\n cf.br ^j\n\
             ^j:\n %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        assert!(
            text.contains("ub.poison : i32") && text.contains("(%x : i32)"),
            "{text}"
        );
    }

    #[test]
    fn phis_that_only_pass_each_others_values_around_are_the_stored_value() {
        // two loop headers that enter each other: h1 = phi(x, h2), h2 = phi(x, h1)
        let src = format!(
            "func.func @f(%c: i1, %x: i32) -> i32 {{\n{SLOT} memref.store %x, %m[%z] : memref<1xi32>\n cf.cond_br %c, ^h1, ^h2\n\
             ^h1:\n cf.cond_br %c, ^h2, ^out\n\
             ^h2:\n cf.cond_br %c, ^h1, ^out\n\
             ^out:\n %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}"
        );
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        // no block takes an argument: the value is %x everywhere
        assert!(
            text.contains("func.return %x : i32") && !text.contains("(%a"),
            "{text}"
        );
    }

    #[test]
    fn a_slot_many_merges_away_from_its_store_is_still_promoted() {
        // 6000 if-then merges in a row between the store and the load
        let mut body = format!(
            "{SLOT} %zero = arith.constant 0 : i32\n memref.store %zero, %m[%z] : memref<1xi32>\n cf.br ^m0\n"
        );
        let n = 6000;
        for k in 0..n {
            body += &format!(
                " ^m{k}:\n cf.cond_br %c, ^a{k}, ^m{next}\n ^a{k}:\n memref.store %x, %m[%z] : memref<1xi32>\n cf.br ^m{next}\n",
                next = k + 1
            );
        }
        body +=
            &format!(" ^m{n}:\n %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n");
        let src = format!("func.func @f(%c: i1, %x: i32) -> i32 {{\n{body}}}");
        let (text, report, ok) = promoted(&src);
        assert!(ok, "{report}");
        assert!(!text.contains("memref."), "still in memory");
    }

    #[test]
    fn a_rank_zero_slot_is_promoted_too() {
        let src = "func.func @f(%x: i32) -> i32 {\n %m = memref.alloca() : memref<i32>\n memref.store %x, %m[] : memref<i32>\n \
                   %v = memref.load %m[] : memref<i32>\n func.return %v : i32\n}";
        let (text, report, ok) = promoted(src);
        assert!(ok, "{report}\n{text}");
        assert!(!text.contains("memref."), "{text}");
        assert!(text.contains("func.return %x : i32"), "{text}");
    }

    #[test]
    fn a_buffer_of_several_elements_is_not_a_slot() {
        let src = "func.func @f(%x: i32) -> i32 {\n %m = memref.alloca() : memref<4xi32>\n %z = arith.constant 0 : index\n \
                   memref.store %x, %m[%z] : memref<4xi32>\n %v = memref.load %m[%z] : memref<4xi32>\n func.return %v : i32\n}";
        let (text, _, _) = promoted(src);
        assert!(text.contains("memref.alloca"), "{text}");
    }
}
