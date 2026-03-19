// =============================================================================
// MARK: Value number type
// =============================================================================

use ahash::AHashMap;
use dark_lang_adt::dom_tree::DomTree;
use smallvec::{SmallVec, smallvec};

use crate::{
    ids::TypeId,
    jit::{
        func_analysis::FuncAnalysis,
        func_id::FuncId,
        hir::{
            BinOp, BlockId, CastOp, CmpOp, FuncAttrs, HirAliasInfo, HirFunc, HirId, HirOp, UnaryOp,
        },
        value::ConstVal,
    },
};

use super::pass::{FuncPass, PassContext, PassResult};

/// Opaque value number.  Two HirIds with the same ValueNumber are
/// provably equal and one can replace the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Vn(u32);

// =============================================================================
// MARK: ValueKey — canonical expression identity
// =============================================================================

/// The key used to look up whether an expression has already been computed.
/// Operands are represented as their value numbers, not raw HirIds, so that
/// two instructions with different HirIds but equivalent operands hash equally.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ValueKey {
    Const(ConstVal, TypeId),
    Param(u32),
    BinOp(BinOp, Vn, Vn, TypeId),
    UnaryOp(UnaryOp, Vn, TypeId),
    Cmp(CmpOp, Vn, Vn),               // result type is always BOOL
    Cast(CastOp, Vn, TypeId, TypeId), // (op, src_vn, src_ty, dst_ty)
    GEP(Vn, Vn, TypeId),              // (base, offset, result_ty)
    Load(Vn, TypeId),                 // (ptr_vn, load_ty)
    PureCall(FuncId, SmallVec<[Vn; 2]>),
}

// =============================================================================
// MARK: GVN state
// =============================================================================

struct GvnState<'a, 'b> {
    /// Global expression table: ValueKey → canonical HirId.
    /// A "scoped" push/pop discipline ensures entries are only visible inside
    /// the dominator subtree that introduced them.
    table: AHashMap<ValueKey, HirId>,

    /// HirId → value number.
    vn_map: AHashMap<HirId, Vn>,

    /// Next fresh value number.
    next_vn: u32,

    /// Alias analysis for load disambiguation.
    alias: &'a HirAliasInfo,

    ctx: &'a PassContext<'b>,
}

impl<'a, 'b> GvnState<'a, 'b> {
    fn new(alias: &'a HirAliasInfo, ctx: &'a PassContext<'b>) -> Self {
        Self {
            table: AHashMap::new(),
            vn_map: AHashMap::new(),
            next_vn: 0,
            alias,
            ctx,
        }
    }

    /// Return the value number for `id`, assigning a fresh one if needed.
    fn vn_of(&mut self, id: HirId, func: &HirFunc) -> Vn {
        if let Some(&v) = self.vn_map.get(&id) {
            return v;
        }

        let vn = match &func.node(id).op {
            HirOp::Const(c) => {
                // Use a deterministic key based on value + type.
                let key = ValueKey::Const(c.clone(), func.node(id).ty);

                if let Some(&existing) = self.table.get(&key) {
                    return self
                        .vn_map
                        .get(&existing)
                        .copied()
                        .unwrap_or_else(|| Vn(self.next_vn))
                        .clone();
                }

                let v = Vn(self.next_vn);
                self.next_vn += 1;
                v
            }
            _ => {
                let v = Vn(self.next_vn);
                self.next_vn += 1;
                v
            }
        };

        self.vn_map.insert(id, vn);
        vn
    }

    /// Compute the ValueKey for `nid`, if the node is eligible for GVN.
    fn make_key(&mut self, nid: HirId, func: &HirFunc) -> Option<ValueKey> {
        let node = func.node(nid);
        match &node.op {
            HirOp::Const(c) => Some(ValueKey::Const(c.clone(), node.ty)),
            HirOp::Param(n) => Some(ValueKey::Param(*n)),
            HirOp::BinOp(op) => {
                let l = self.vn_of(node.inputs[0], func);
                let r = self.vn_of(node.inputs[1], func);
                // Canonicalise commutative ops so (a+b) and (b+a) share a key.
                let (l, r) = if is_commutative_binop(*op) && l.0 > r.0 {
                    (r, l)
                } else {
                    (l, r)
                };
                Some(ValueKey::BinOp(*op, l, r, node.ty))
            }
            HirOp::UnaryOp(op) => {
                let s = self.vn_of(node.inputs[0], func);
                Some(ValueKey::UnaryOp(*op, s, node.ty))
            }
            HirOp::Cmp(op) => {
                let l = self.vn_of(node.inputs[0], func);
                let r = self.vn_of(node.inputs[1], func);
                let (op, l, r) = canonicalise_cmp(*op, l, r);
                Some(ValueKey::Cmp(op, l, r))
            }
            HirOp::Cast(op) => {
                // inputs[0] = src_ty node, inputs[1] = value
                let s = self.vn_of(node.inputs[1], func);
                let src_ty = func.node(node.inputs[1]).ty;
                Some(ValueKey::Cast(*op, s, src_ty, node.ty))
            }
            HirOp::GetElemPtr => {
                let base = self.vn_of(node.inputs[0], func);
                let off = self.vn_of(node.inputs[1], func);
                Some(ValueKey::GEP(base, off, node.ty))
            }
            HirOp::Call { target, .. } => match target {
                crate::jit::hir::CallTarget::Direct(func_id) => {
                    let attrs = self.ctx.module.borrow().func_info(*func_id).attrs;
                    if attrs.contains(FuncAttrs::PURE) {
                        let mut args: SmallVec<[Vn; 2]> = smallvec![];

                        for &arg in node.inputs.iter() {
                            args.push(self.vn_of(arg, func));
                        }

                        Some(ValueKey::PureCall(*func_id, args))
                    } else {
                        None
                    }
                }
                _ => None,
            },
            // Load is eligible only when we can prove the pointer is the same
            // and no intervening store to an aliasing pointer exists.
            // The alias check is done in process_block, not here.
            HirOp::Load => {
                let ptr_vn = self.vn_of(node.inputs[0], func);
                Some(ValueKey::Load(ptr_vn, node.ty))
            }
            // Not eligible for GVN.
            _ => None,
        }
    }
}

pub struct GvnPass;

impl FuncPass for GvnPass {
    fn name(&self) -> &'static str {
        "gvn"
    }

    fn run(&mut self, fid: FuncId, analysis: &mut FuncAnalysis, ctx: &PassContext) -> PassResult {
        let mut func = {
            let mut m = ctx.module.borrow_mut();
            let attr = m.func_info(fid).attrs;
            let mut f = HirFunc::new();
            f.attrs = attr;
            std::mem::replace(m.func_info_mut(fid), f)
        };

        let _ = analysis.alias(&func);
        let _ = analysis.dom_tree(&func);

        let mut state = GvnState::new(analysis.alias_ref(), ctx);
        let mut changed = false;
        let mut replacements: Vec<(HirId, HirId)> = Vec::new();

        gvn_dfs(
            &mut func,
            BlockId::BB_ENTRY,
            analysis.dom_tree_ref(),
            &mut state,
            &mut replacements,
            &mut changed,
            ctx,
        );

        for (old, new) in replacements {
            func.replace_uses(old, new);
            func.neuter(old);
        }

        *ctx.module.borrow_mut().func_info_mut(fid) = func;

        if changed {
            analysis.on_node_changed();
        }

        PassResult {
            changed,
            errors: vec![],
        }
    }
}

fn gvn_dfs(
    func: &HirFunc,
    bid: BlockId,
    dom_tree: &DomTree<BlockId>,
    state: &mut GvnState,
    replacements: &mut Vec<(HirId, HirId)>,
    changed: &mut bool,
    ctx: &PassContext,
) {
    // ── Step 1: process this block, collect what we inserted ──────────────────
    let inserted_keys = process_block(func, bid, state, replacements, changed, ctx);

    // ── Step 2: recurse into dominated children WHILE our keys are still live ─
    for &child in dom_tree.children(bid) {
        gvn_dfs(func, child, dom_tree, state, replacements, changed, ctx);
    }

    // ── Step 3: scope exit — remove our entries so siblings can't see them ────
    for key in inserted_keys {
        state.table.remove(&key);
    }
}

// =============================================================================
// MARK: process_block
// =============================================================================

fn process_block(
    func: &HirFunc,
    bid: BlockId,
    state: &mut GvnState,
    replacements: &mut Vec<(HirId, HirId)>,
    changed: &mut bool,
    ctx: &PassContext,
) -> Vec<ValueKey> {
    // Track which keys we insert in this block so we can remove them on exit
    // (scoped visibility — only dominated blocks should see our definitions).
    let mut inserted_keys: Vec<ValueKey> = Vec::new();

    // Track stores in this block for load aliasing.
    let mut stores_in_block: Vec<HirId> = Vec::new();

    let insts: Vec<HirId> = func.block(bid).insts.clone();

    for nid in insts {
        // Assign a vn to this node unconditionally (needed for operand lookup).
        let _ = state.vn_of(nid, func);

        // Check if this is a Store — track it for load aliasing.
        if matches!(func.node(nid).op, HirOp::Store) {
            stores_in_block.push(nid);
            continue; // stores are never redundant
        }

        // Calls / Atomics / Fences invalidate all load entries in the table
        // (conservative: assume everything may alias).
        if is_barrier(func, nid, ctx) {
            // Remove all Load keys from the table.
            inserted_keys.retain(|k| {
                if matches!(k, ValueKey::Load(..)) {
                    state.table.remove(k);
                    false
                } else {
                    true
                }
            });
            stores_in_block.clear();
            continue;
        }

        // For Load nodes, check whether an intervening store to an aliasing
        // pointer exists between the previous definition of this load and here.
        if matches!(func.node(nid).op, HirOp::Load) {
            let ptr_id = func.node(nid).inputs[0];
            let aliased = stores_in_block.iter().any(|&st| {
                let st_ptr = func.node(st).inputs[0];
                !state.alias.store_does_not_affect_load(st_ptr, ptr_id)
            });

            if aliased {
                continue;
            } // can't CSE this load
        }

        let key = match state.make_key(nid, func) {
            Some(k) => k,
            None => continue,
        };

        if let Some(&canonical) = state.table.get(&key) {
            // Found a redundant computation — schedule replacement.
            if canonical != nid {
                replacements.push((nid, canonical));
                // Update vn_map so downstream instructions using nid
                // get the canonical's vn.
                let canon_vn = *state.vn_map.get(&canonical).unwrap();
                state.vn_map.insert(nid, canon_vn);
                *changed = true;
            }
        } else {
            // First occurrence — register as canonical.
            state.table.insert(key.clone(), nid);
            inserted_keys.push(key);
        }
    }

    inserted_keys
}

// =============================================================================
// MARK: Helpers
// =============================================================================

/// True if the node is a memory/execution barrier: call, atomic, fence.
/// After a barrier we must not reuse a previously cached Load result.
fn is_barrier(func: &HirFunc, nid: HirId, ctx: &PassContext) -> bool {
    match &func.node(nid).op {
        HirOp::Call { target, .. } => match target {
            crate::jit::hir::CallTarget::Direct(func_id) => !ctx
                .module
                .borrow()
                .func_info(*func_id)
                .attrs
                .contains(FuncAttrs::PURE),
            _ => true,
        },
        HirOp::Atomic(_) | HirOp::Fence(_) => true,
        _ => false,
    }
}

fn is_commutative_binop(op: BinOp) -> bool {
    use BinOp::*;
    matches!(
        op,
        Add | Mul | And | Or | Xor | FAdd | FMul | SMin | SMax | UMin | UMax | FMin | FMax
    )
}

/// Canonicalise a comparison so that (a < b) and (b > a) share the same key.
fn canonicalise_cmp(op: CmpOp, l: Vn, r: Vn) -> (CmpOp, Vn, Vn) {
    use CmpOp::*;
    // For symmetric ops (Eq, Ne) canonicalise by vn order.
    match op {
        Eq | Ne => {
            if l.0 > r.0 {
                (op, r, l)
            } else {
                (op, l, r)
            }
        }
        // Swap lt↔gt etc. when operands are out of order.
        Slt if l.0 > r.0 => (Sgt, r, l),
        Sle if l.0 > r.0 => (Sge, r, l),
        Ult if l.0 > r.0 => (Ugt, r, l),
        Ule if l.0 > r.0 => (Uge, r, l),
        FOeq if l.0 > r.0 => (FOeq, r, l),
        FOlt if l.0 > r.0 => (FOgt, r, l),
        FOle if l.0 > r.0 => (FOge, r, l),
        _ => (op, l, r),
    }
}
