use ahash::{AHashMap, AHashSet};
use dark_lang_adt::dom_tree::DomTree;

use crate::{
    ids::TypeId,
    jit::{
        func_analysis::FuncAnalysis,
        func_id::FuncId,
        hir::{BlockId, HirAliasInfo, HirFunc, HirId, HirNode, HirOp},
        value::ConstVal,
    },
};

use super::pass::{FuncPass, PassResult};

pub struct Mem2RegPass;

impl Mem2RegPass {
    pub fn new() -> Self {
        Self
    }
}

impl FuncPass for Mem2RegPass {
    fn name(&self) -> &'static str {
        "mem2reg"
    }

    fn run(
        &mut self,
        fid: FuncId,
        analysis: &mut FuncAnalysis,
        ctx: &super::pass::PassContext,
    ) -> super::pass::PassResult {
        let mut m = ctx.module.borrow_mut();
        let func = m.func_info_mut(fid);

        let alias = analysis.alias(func);

        let promotable = find_promotable(func, &alias);
        if promotable.is_empty() {
            return PassResult::ok();
        }

        let dt = analysis.dom_tree(func);

        // ── Phase 1: φ-insertion ──────────────────────────────────────────────
        //
        // For each promotable alloc A:
        //   def_blocks(A) = blocks that contain a Store to A.
        //   IDF(def_blocks(A)) = blocks that need a φ for A.
        //
        // phi_map[alloc][block] = the HirId of the φ-node inserted there.
        let mut phi_map: AHashMap<HirId, AHashMap<BlockId, HirId>> = AHashMap::new();

        for &alloc in &promotable {
            let alloc_ty = pointee_type(func, alloc);
            let def_blocks = def_blocks_for(func, alloc);
            let idf = dt.idf(def_blocks.iter().copied());

            let mut block_to_phi: AHashMap<BlockId, HirId> = AHashMap::new();
            for blk in idf {
                // Insert an empty φ-node (inputs added during renaming).
                let phi_id = func.phi(blk, alloc_ty);
                block_to_phi.insert(blk, phi_id);
            }

            phi_map.insert(alloc, block_to_phi);
        }

        // ── Phase 2: renaming ─────────────────────────────────────────────────
        //
        // Stack of current definitions per alloc, threaded through the dom tree.
        // current_def[alloc] = stack of (defining HirId).
        // We use a Vec as a stack; the top is the most recent definition.
        let mut current_def: AHashMap<HirId, Vec<HirId>> =
            promotable.iter().map(|&a| (a, vec![])).collect();

        let mut nodes_to_remove: AHashSet<HirId> = AHashSet::new();

        rename(
            func,
            dt,
            BlockId::BB_ENTRY,
            &promotable,
            &phi_map,
            &mut current_def,
            &mut nodes_to_remove,
        );

        for (_, block) in func.blocks_mut() {
            block.insts.retain(|id| !nodes_to_remove.contains(id));
        }

        // Invalidate analysis that depends on nodes/memory.
        analysis.on_mem2reg();

        PassResult::changed()
    }
}

/// Collect all Alloc nodes that are safe to promote.
fn find_promotable(func: &HirFunc, alias: &HirAliasInfo) -> Vec<HirId> {
    let mut out = Vec::new();

    for (_, block) in func.blocks() {
        for &nid in &block.insts {
            let node = func.node(nid);
            if !matches!(node.op, HirOp::Alloc { .. } | HirOp::AllocStack { .. }) {
                continue;
            }

            if alias.is_local_noalias(nid) && all_uses_are_load_store(func, nid) {
                out.push(nid);
            }
        }
    }

    out
}

/// True if every use of `ptr` in the function is a direct Load or Store.
/// A use as a Call argument, GEP base, or Store *value* (not ptr) disqualifies.
fn all_uses_are_load_store(func: &HirFunc, ptr: HirId) -> bool {
    for (_, block) in func.blocks() {
        for &nid in &block.insts {
            let node = func.node(nid);
            for (i, &inp) in node.inputs.iter().enumerate() {
                if inp != ptr {
                    continue;
                }

                match &node.op {
                    // Load: input 0 is the pointer — OK.
                    HirOp::Load => {}
                    // Store: input 0 is the pointer, input 1 is the value.
                    // Using ptr as the *value* (input 1) means it escapes.
                    HirOp::Store => {
                        if i == 1 {
                            // a = alloc(..);
                            // store(b, a);
                            return false;
                        } // ptr stored into memory
                    }
                    // Any other use — escapes.
                    _ => return false,
                }
            }
        }
    }

    true
}

/// Collect the set of blocks that contain a Store to `alloc`.
fn def_blocks_for(func: &HirFunc, alloc: HirId) -> Vec<BlockId> {
    let mut blocks = Vec::new();
    for (bid, block) in func.blocks() {
        for &nid in &block.insts {
            let node = func.node(nid);
            if matches!(node.op, HirOp::Store) && node.inputs.get(0) == Some(&alloc) {
                blocks.push(bid);
                break; // one Store per block is enough for IDF
            }
        }
    }
    blocks
}

/// The type of value stored into / loaded from `alloc`.
/// We look for the first Store to `alloc` and use the type of its value operand.
/// Falls back to I64 if no Store found (uninitialized alloc — undefined behaviour).
fn pointee_type(func: &HirFunc, alloc: HirId) -> TypeId {
    for (_, block) in func.blocks() {
        for &nid in &block.insts {
            let node = func.node(nid);
            if matches!(node.op, HirOp::Store) && node.inputs.get(0) == Some(&alloc) {
                if let Some(&val) = node.inputs.get(1) {
                    return func.node(val).ty;
                }
            }
        }
    }
    TypeId::I64
}

fn rename(
    func: &mut HirFunc,
    dt: &DomTree<BlockId>,
    block: BlockId,
    promotable: &[HirId],
    phi_map: &AHashMap<HirId, AHashMap<BlockId, HirId>>,
    current_def: &mut AHashMap<HirId, Vec<HirId>>,
    to_remove: &mut AHashSet<HirId>,
) {
    // Track how many definitions we push in this block so we can pop them
    // when we leave the subtree (restore the stack to the parent's state).
    let mut pushed: AHashMap<HirId, usize> = AHashMap::new();

    // ── Step A: if this block has a φ for any alloc, that φ is now the
    //            current definition for that alloc.
    for &alloc in promotable {
        if let Some(phi_id) = phi_map.get(&alloc).and_then(|m| m.get(&block)) {
            current_def.get_mut(&alloc).unwrap().push(*phi_id);
            *pushed.entry(alloc).or_insert(0) += 1;
        }
    }

    // ── Step B: walk instructions in order, rewriting Loads and Stores.
    //
    // We must iterate with indices because we may need to look up nodes by
    // HirId after mutating (we don't mutate the insts Vec here — we only
    // mark nodes for removal and add φ inputs).
    let insts: Vec<HirId> = func.block(block).insts.clone();

    for nid in insts {
        match &func.node(nid).op {
            HirOp::Store => {
                let inputs = func.node(nid).inputs.as_slice();
                let ptr_id = inputs[0];
                let val_id = inputs[1];

                if promotable.contains(&ptr_id) {
                    // Record `val_id` as the new current definition.
                    current_def.get_mut(&ptr_id).unwrap().push(val_id);
                    *pushed.entry(ptr_id).or_insert(0) += 1;
                    // The Store itself is dead.
                    to_remove.insert(nid);
                }
            }

            HirOp::Load => {
                let ptr_id = func.node(nid).inputs[0];
                if promotable.contains(&ptr_id) {
                    let reaching = current_def[&ptr_id].last().copied();
                    match reaching {
                        Some(def_id) => {
                            // Replace all uses of `nid` (the load result) with `def_id`.
                            replace_uses(func, nid, def_id);
                        }
                        None => {
                            // Load of an uninitialized alloc — replace with Undef.
                            let ty = func.node(nid).ty;
                            let undef =
                                func.push_node(HirNode::new(HirOp::Const(ConstVal::Undef), ty));
                            // Insert undef at the top of this block.
                            func.block_mut(block).insts.insert(0, undef);
                            replace_uses(func, nid, undef);
                        }
                    }

                    to_remove.insert(nid);
                }
            }
            // φ-nodes inserted by phase 1: already recorded in step A above.
            _ => {}
        }
    }

    // ── Step C: for each successor, fill in the φ-node inputs that correspond
    //            to this block.
    let succs: Vec<BlockId> = func.block(block).succs.clone();
    for succ in succs {
        for &alloc in promotable {
            if let Some(&phi_id) = phi_map.get(&alloc).and_then(|m| m.get(&succ)) {
                let reaching = current_def[&alloc].last().copied();
                if let Some(def_id) = reaching {
                    func.add_phi_input(phi_id, block, def_id);
                } else {
                    // Undef — alloc has no reaching store on this path.
                    let ty = func.node(phi_id).ty;
                    let undef = func.push_node(HirNode::new(HirOp::Const(ConstVal::Undef), ty));
                    func.block_mut(block).insts.insert(0, undef);
                    func.add_phi_input(phi_id, block, undef);
                }
            }
        }
    }

    // ── Step D: recurse into dom-tree children (pre-order).
    let children: Vec<BlockId> = dt.children(block).to_vec();
    for child in children {
        rename(func, dt, child, promotable, phi_map, current_def, to_remove);
    }

    // ── Step E: pop definitions pushed in this block (restore parent state).
    for (alloc, count) in pushed {
        let stack = current_def.get_mut(&alloc).unwrap();
        for _ in 0..count {
            stack.pop();
        }
    }

    // ── Step F: mark the Alloc itself for removal if all uses are gone.
    //            (they will be after renaming completes)
    for &alloc in promotable {
        to_remove.insert(alloc);
    }
}

/// Replace every use of `old` with `new` across the entire function.
///
/// This is a full scan — O(n·k).  For large functions a proper use-list
/// would be faster, but Mem2Reg runs once before most of the IR exists,
/// so the constant is acceptable.
fn replace_uses(func: &mut HirFunc, old: HirId, new: HirId) {
    // Collect all node ids first to avoid borrow issues.
    let all_nodes: Vec<HirId> = func.nodes().map(|(id, _)| id).collect();

    for nid in all_nodes {
        let node = func.node_mut(nid);
        for inp in &mut node.inputs {
            if *inp == old {
                *inp = new;
            }
        }
        // Also patch φ predecessor lists (they don't appear in `inputs` but
        // are stored in `NodeAux::PhiPreds` — the values are in `inputs` so
        // the loop above handles them already).
    }
}
