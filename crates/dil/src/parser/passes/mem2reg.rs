//! `mem2reg`: a stack slot that is only loaded from and stored to becomes SSA values.
//!
//! ```text
//! %m = memref.alloca() : memref<1xi32>             cf.cond_br %c, ^a, ^b
//! ^a:  memref.store %x, %m[%z]   cf.br ^j          ^a:  cf.br ^j(%x)
//! ^b:  memref.store %y, %m[%z]   cf.br ^j     =>   ^b:  cf.br ^j(%y)
//! ^j:  %v = memref.load %m[%z]                     ^j(%v: i32): …
//! ```
//!
//! A slot is promotable when it is a `memref.alloca` of exactly one element, and every use is a
//! load or store of it with constant-zero indices (or the final `dealloc`), in the region the
//! `alloca` is in, with the element type. Anything else that touches it (a call, a store of the
//! address, a branch argument) lets it escape, and it stays in memory.
//!
//! The values come from Braun et al., "Simple and Efficient Construction of SSA Form": the value
//! at the start of a block is that of the end of its only predecessor, or a new block argument
//! (a phi) taking the value from each predecessor. The blocks are all known, so the phis are made
//! up front (not as the CFG is built) and the trivial ones, which take one value however they are
//! entered, are removed before anything is edited. Where no value reaches a load (it reads before
//! any store), the slot is left alone: there is nothing to put in its place.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::index::Index;

use crate::parser::{
    ir::{
        ids::{BlockId, OpId, RegionId, TypeId, ValueId},
        module::Module,
        op::RegionKind,
        types::{Dim, Type},
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult},
    rewrite::Matchers,
};

/// Merges nested deeper than this are not followed: the slot stays in memory. The walk recurses
/// once per merge point between a load and the stores that reach it.
const MAX_DEPTH: usize = 4000;

#[derive(Default)]
pub struct Mem2RegPass;

impl Pass for Mem2RegPass {
    fn name(&self) -> &'static str {
        "mem2reg"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let plans = find_plans(cx.module(), cx.ctx(), target);
        if plans.is_empty() {
            return Ok(());
        }
        let promoted = plans.len() as u64;
        let mut editor = cx.edit()?;
        for plan in plans {
            apply(&mut editor, plan);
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
    result: ValueId,
    elem: TypeId,
    region: RegionId,
    accesses: Vec<(OpId, Kind)>,
    deallocs: Vec<OpId>,
    escaped: bool,
}

fn find_plans(module: &Module, ctx: &crate::parser::ir::context::Context, target: OpId) -> Vec<Plan> {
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
        let Some(Type::Memref { elem, dims, attrs }) = ctx.get_type(module.value(result).ty).cloned() else { continue };
        let one_element = dims.iter().all(|d| matches!(d, Dim::Fixed(1)));
        if !one_element || attrs.is_valid() || !data.parent.is_valid() {
            continue;
        }
        let region = module.block(data.parent).parent;
        if !matches!(module.region(region).kind, RegionKind::SsaCfg | RegionKind::Callable) {
            continue;
        }
        by_value.insert(result, slots.len());
        slots.push(Slot { alloca: op, result, elem, region, accesses: Vec::new(), deallocs: Vec::new(), escaped: false });
    }
    if slots.is_empty() {
        return Vec::new();
    }

    // every use of every slot
    let m = Matchers::new(module, ctx);
    let zero_indices = |op: OpId, from: usize| {
        module.op(op).operands[from..].iter().all(|u| m.const_int(u.value) == Some(0))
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
            let Some(&s) = by_value.get(&used.value) else { continue };
            let slot = &mut slots[s];
            let in_region = data.parent.is_valid() && module.block(data.parent).parent == slot.region;
            match (module.get_string(data.name), i) {
                ("memref.load", 0) if in_region && data.results.len() == 1 && zero_indices(op, 1) => {
                    let r = data.results[0].0;
                    if module.value(r).ty == slot.elem {
                        slot.accesses.push((op, Kind::Load(r)));
                    } else {
                        slot.escaped = true;
                    }
                }
                ("memref.store", 1) if in_region && data.operands.len() >= 2 && zero_indices(op, 2) => {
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
        let edges = regions.entry(slot.region).or_insert_with(|| edges_of(module, slot.region));
        if let Some(plan) = plan_slot(module, edges, slot) {
            plans.push(plan);
        }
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
}

impl Walk<'_> {
    fn end(&mut self, block: BlockId, depth: usize) -> Option<Val> {
        match self.last_store.get(&block) {
            Some(&v) => Some(v),
            None => self.start(block, depth),
        }
    }

    /// The value of the slot where `block` begins; `None` when nothing is stored on some way there.
    fn start(&mut self, block: BlockId, depth: usize) -> Option<Val> {
        if let Some(&v) = self.start.get(&block) {
            return Some(v);
        }
        if depth > MAX_DEPTH {
            return None;
        }
        // up the chain of blocks with one predecessor and no store, to what gives the value
        let mut chain = vec![block];
        let mut seen: AHashSet<BlockId> = AHashSet::from([block]);
        let base = loop {
            let cur = *chain.last().expect("the chain is not empty");
            let edges = self.edges.get(&cur).map_or(&[][..], |e| e.as_slice());
            match edges {
                // the entry, or a block nothing reaches
                [] => return None,
                [(from, ..)] => {
                    let from = *from;
                    if let Some(&v) = self.last_store.get(&from).or_else(|| self.start.get(&from)) {
                        break v;
                    }
                    if !seen.insert(from) {
                        return None; // a loop nothing enters
                    }
                    chain.push(from);
                }
                _ => break self.merge(cur, depth)?,
            }
        };
        for b in chain {
            self.start.insert(b, base);
        }
        Some(base)
    }

    /// A phi at `block`, taking the value at the end of each predecessor.
    fn merge(&mut self, block: BlockId, depth: usize) -> Option<Val> {
        let id = self.phis.len();
        let edges = self.edges[&block].clone();
        self.phis.push(Phi { block, edges: edges.clone(), ops: Vec::new(), replaced: None });
        self.start.insert(block, Val::Phi(id));
        for (from, ..) in edges {
            let v = self.end(from, depth + 1)?;
            self.phis[id].ops.push(v);
        }
        Some(Val::Phi(id))
    }
}

fn plan_slot(module: &Module, edges: &AHashMap<BlockId, Vec<Edge>>, slot: Slot) -> Option<Plan> {
    // the accesses block by block, in program order
    let blocks: AHashSet<BlockId> = slot.accesses.iter().map(|(op, _)| module.op(*op).parent).collect();
    let kinds: AHashMap<OpId, &Kind> = slot.accesses.iter().map(|(op, k)| (*op, k)).collect();
    let mut walk = Walk { edges, last_store: AHashMap::new(), start: AHashMap::new(), phis: Vec::new() };
    let mut order: Vec<(BlockId, Vec<OpId>)> = Vec::new();
    for &block in &blocks {
        let ops: Vec<OpId> = module.block_ops(block).filter(|op| kinds.contains_key(op)).collect();
        for op in &ops {
            if let Kind::Store(v) = kinds[op] {
                walk.last_store.insert(block, Val::Real(*v));
            }
        }
        order.push((block, ops));
    }

    let mut loads = Vec::new();
    let mut stores = Vec::new();
    let mut load_value: AHashMap<ValueId, Val> = AHashMap::new();
    for (block, ops) in order {
        let mut current: Option<Val> = None;
        for op in ops {
            match kinds[&op] {
                Kind::Store(v) => {
                    current = Some(Val::Real(*v));
                    stores.push(op);
                }
                Kind::Load(result) => {
                    let value = match current {
                        Some(v) => v,
                        None => {
                            let v = walk.start(block, 0)?;
                            current = Some(v);
                            v
                        }
                    };
                    load_value.insert(*result, value);
                    loads.push((op, *result, value));
                }
            }
        }
    }

    let mut plan = Plan {
        alloca: slot.alloca,
        elem: slot.elem,
        stores,
        deallocs: slot.deallocs,
        loads,
        phis: walk.phis,
        load_value,
    };
    remove_trivial_phis(&mut plan);
    Some(plan)
}

impl Plan {
    /// What `v` stands for once the loads and the trivial phis are gone.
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
            };
        }
    }
}

/// A phi that takes one value however it is entered (other than itself) is that value.
fn remove_trivial_phis(plan: &mut Plan) {
    loop {
        let mut changed = false;
        for i in 0..plan.phis.len() {
            if plan.phis[i].replaced.is_some() {
                continue;
            }
            let mut only: Option<Val> = None;
            let mut trivial = true;
            for k in 0..plan.phis[i].ops.len() {
                let v = plan.resolve(plan.phis[i].ops[k]);
                if v == Val::Phi(i) {
                    continue;
                }
                match only {
                    None => only = Some(v),
                    Some(u) if u == v => {}
                    Some(_) => {
                        trivial = false;
                        break;
                    }
                }
            }
            if let (true, Some(u)) = (trivial, only) {
                plan.phis[i].replaced = Some(u);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

// MARK: Editing

fn apply(editor: &mut Editor<'_>, mut plan: Plan) {
    // the phis a load reaches, directly or through another phi, get a block argument
    let mut used: AHashSet<usize> = AHashSet::new();
    let mut pending: Vec<usize> = plan
        .loads
        .iter()
        .filter_map(|&(.., v)| match plan.resolve(v) {
            Val::Phi(i) => Some(i),
            Val::Real(_) => None,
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
    let value_of = |plan: &Plan, v: Val| match plan.resolve(v) {
        Val::Real(x) => x,
        Val::Phi(i) => argument[&i],
    };
    for &i in &order {
        for k in 0..plan.phis[i].edges.len() {
            let (_, term, succ) = plan.phis[i].edges[k];
            let value = value_of(&plan, plan.phis[i].ops[k]);
            editor.append_successor_arg(term, succ, value);
        }
    }

    for &store in &plan.stores {
        editor.erase_op(store);
    }
    let loads = std::mem::take(&mut plan.loads);
    for (load, result, v) in loads {
        let value = value_of(&plan, v);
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
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse("verify-structure, mem2reg, verify-structure, verify-types", &registry).expect("known passes");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        (text(&c.ctx, &c.module), capture.take().split_whitespace().collect::<Vec<_>>().join(" "), ok)
    }

    fn text(ctx: &Context, module: &Module) -> String {
        let mut out = String::new();
        crate::parser::ir::dumper::Writer::new(&mut out).write_module(ctx, module).expect("prints");
        out
    }

    const SLOT: &str = " %m = memref.alloca() : memref<1xi32>\n %z = arith.constant 0 : index\n";

    #[test]
    fn a_store_and_a_load_in_one_block_become_the_stored_value() {
        let src = format!("func.func @f(%x: i32) -> i32 {{\n{SLOT} memref.store %x, %m[%z] : memref<1xi32>\n %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}");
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
        assert!(text.contains("cf.br ^bb") || text.contains("cf.br ^j"), "{text}");
        assert!(text.contains("(%x : i32)") && text.contains("(%y : i32)"), "{text}");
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
        assert!(text.contains("%zero : i32") && text.contains("%next : i32"), "{text}");
    }

    #[test]
    fn a_slot_that_is_only_stored_to_disappears() {
        let src = format!("func.func @f(%x: i32) {{\n{SLOT} memref.store %x, %m[%z] : memref<1xi32>\n func.return\n}}");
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
        assert!(text.contains("memref.alloca") && text.contains("memref.load"), "{text}");
    }

    #[test]
    fn a_read_before_any_store_stays_in_memory() {
        let src = format!("func.func @f() -> i32 {{\n{SLOT} %v = memref.load %m[%z] : memref<1xi32>\n func.return %v : i32\n}}");
        let (text, _, _) = promoted(&src);
        assert!(text.contains("memref.alloca") && text.contains("memref.load"), "{text}");
    }

    #[test]
    fn a_buffer_of_several_elements_is_not_a_slot() {
        let src = "func.func @f(%x: i32) -> i32 {\n %m = memref.alloca() : memref<4xi32>\n %z = arith.constant 0 : index\n \
                   memref.store %x, %m[%z] : memref<4xi32>\n %v = memref.load %m[%z] : memref<4xi32>\n func.return %v : i32\n}";
        let (text, _, _) = promoted(src);
        assert!(text.contains("memref.alloca"), "{text}");
    }
}
