//! Stage A: lower a concrete (already `vm.*`-lowered) function to a flat
//! [`VmFunction`]. Naive one-slot-per-value allocation, RPO linearization,
//! block-arg → register-move out-of-SSA, two-pass label resolution.
//!
//! Liveness-based slot reuse (Stage B), critical-edge splitting (Stage C), and
//! generic subst threading (Stage D) build on this.

use ahash::AHashMap;
use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;

use crate::old_parser::ir::{
    block::OpDetail,
    context::Context,
    ids::{BlockId, OpId, ValueId},
    module::IrModule,
    operand::IrOperand,
};
use crate::old_parser::op::OpFlags;
use crate::old_parser::pass::dominance::RegionCfg;
use dark_lang_adt::dom_tree::Cfg;

use super::function::{VmFunction, VmParam};
use super::insn::{ConstVal, InsnOp, Pc, Slot, VmInsn};

/// Lower one concrete function (its body fully `vm.*` + `ctrl` branches) to a
/// `VmFunction`. Stage A — naive slots, no liveness/edge-split.
pub fn lower_function(module: &IrModule, _ctx: &Context, func_op: OpId) -> VmFunction {
    let fi = module
        .op_func(func_op)
        .expect("lower_function: not a function");
    let name = module.get_ident(fi.name).to_string();
    let body = fi.body;
    if !body.is_valid() {
        return VmFunction {
            name,
            ..Default::default()
        };
    }
    let block_ids: Vec<BlockId> = module.region(body).blocks.clone();

    // ── 1. Slot allocation (Stage B: liveness + linear-scan reuse) ────────────
    let param_vals: Vec<ValueId> = fi.params.iter().map(|p| p.value).collect();
    let (slot_of, num_slots) = super::regalloc::allocate(module, &block_ids, &param_vals);
    let slot = |v: ValueId| -> Slot { slot_of[&v] };

    let params: Vec<VmParam> = fi
        .params
        .iter()
        .map(|p| VmParam {
            slot: slot(p.value),
            name: p.name,
            span: p.name_token,
        })
        .collect();

    // ── 2. Linearization order (RPO) + label→block-index map ──────────────────
    let cfg = RegionCfg::build(module, &block_ids);
    let order: Vec<usize> = cfg.rpo().iter().map(|n| n.0 as usize).collect();
    let label_to_idx: AHashMap<IdentifierId, usize> = block_ids
        .iter()
        .enumerate()
        .map(|(i, &bid)| (module.block(bid).label, i))
        .collect();

    // ── 3. Emit; record block→start-Pc; collect branch fixups (insn → block) ──
    let mut code: Vec<VmInsn> = Vec::new();
    let mut const_pool: Vec<ConstVal> = Vec::new();
    let mut line_table: Vec<(u32, crate::old_parser::ir::loc::TokenSpanIndex)> = Vec::new();
    let mut block_start: Vec<Option<Pc>> = vec![None; block_ids.len()];
    let mut fixups: Vec<(usize, usize)> = Vec::new(); // (insn idx, target block idx)

    let emit_edge_moves = |code: &mut Vec<VmInsn>, target_bid: BlockId, br_args: &[IrOperand]| {
        // `br ^bb(%a, %b)` → `move slot(bb.arg_i) ← slot(%a_i)` for each arg.
        let target_params = module.block(target_bid).args.clone();
        for (i, arg) in br_args.iter().enumerate() {
            if let IrOperand::Ssa(v) = arg {
                if let Some(&dst) = target_params.get(i) {
                    let (d, s) = (slot(dst), slot(*v));
                    // Coalesced edge → no-op move, drop it.
                    if d != s {
                        code.push(VmInsn::mov(d, s));
                    }
                }
            }
        }
    };

    for (lin_i, &bidx) in order.iter().enumerate() {
        block_start[bidx] = Some(Pc(code.len() as u32));
        let bid = block_ids[bidx];
        let next_bidx = order.get(lin_i + 1).copied();

        let ops: Vec<OpId> = module.block_ops(bid).collect();
        for oid in ops {
            let op = module.op(oid);
            let span = op.src_token;
            let is_term = op.flags.contains(OpFlags::IS_TERMINATOR);
            let vmop = match op.detail {
                OpDetail::Vm(vm) => Some(vm),
                _ => None,
            };
            let name = module.get_string(op.op_name);
            let pc_here = code.len();

            if !is_term {
                // Ordinary value-producing op.
                let vm = vmop.unwrap_or_else(|| {
                    panic!(
                        "lower_function: non-vm op `{name}` in body (run lower_to_vm / mono first)"
                    )
                });
                let mut insn = VmInsn::new(InsnOp::Vm(vm));
                if let Some(&r) = op.results.first() {
                    insn.dst = Some(slot(r));
                }
                for operand in &op.operands {
                    match operand {
                        IrOperand::Ssa(v) => insn.srcs.push(slot(*v)),
                        IrOperand::Global(g) => insn.callee = Some(*g),
                        IrOperand::IntLit { id, .. } => {
                            insn.imm = const_pool.len() as u64;
                            const_pool.push(ConstVal::Int(*id));
                        }
                        IrOperand::BoolLit(b) => {
                            insn.imm = const_pool.len() as u64;
                            const_pool.push(ConstVal::Bool(*b));
                        }
                        IrOperand::RealLit { id, .. } => {
                            insn.imm = const_pool.len() as u64;
                            const_pool.push(ConstVal::Real(*id));
                        }
                        _ => {}
                    }
                }
                code.push(insn);
                line_table.push((pc_here as u32, span));
                continue;
            }

            // ── Terminators ──
            line_table.push((pc_here as u32, span));
            match (vmop, name) {
                // vm.ret / vm.trap / vm.unreachable (lowered early).
                (Some(vm), _) => {
                    let mut insn = VmInsn::new(InsnOp::Vm(vm));
                    for operand in &op.operands {
                        if let IrOperand::Ssa(v) = operand {
                            insn.srcs.push(slot(*v));
                        }
                    }
                    code.push(insn);
                }
                // ctrl.br ^bb(args)
                (None, "ctrl.br") => {
                    if let Some(IrOperand::BlockRef { label, args, .. }) = op.operands.first() {
                        let tgt = label_to_idx[label];
                        let tbid = block_ids[tgt];
                        emit_edge_moves(&mut code, tbid, args);
                        if next_bidx != Some(tgt) {
                            let mut br = VmInsn::new(InsnOp::Vm(crate::old_parser::ops::vm::VmOp::Br));
                            fixups.push((code.len(), tgt));
                            br.target = Some(Pc(0)); // placeholder, backpatched
                            code.push(br);
                        }
                    }
                }
                // ctrl.cond_br %c, ^then(args?), ^else(args?)
                (None, "ctrl.cond_br") => {
                    let mut cond: Option<ValueId> = None;
                    let mut targets: Vec<(usize, &Vec<IrOperand>)> = Vec::new();
                    for operand in &op.operands {
                        match operand {
                            IrOperand::Ssa(v) if cond.is_none() => cond = Some(*v),
                            IrOperand::BlockRef { label, args, .. } => {
                                targets.push((label_to_idx[label], args));
                            }
                            _ => {}
                        }
                    }
                    let (then_idx, then_args) = targets[0];
                    let (else_idx, else_args) = targets[1];
                    // Stage A: assume no block args on cond_br edges (critical-edge
                    // handling = Stage C). Diagnose if present.
                    debug_assert!(
                        then_args.is_empty() && else_args.is_empty(),
                        "cond_br edge args need critical-edge splitting (Stage C)"
                    );
                    // cond_br %c, then ; fall through to else (else block next).
                    let mut cbr = VmInsn::new(InsnOp::Vm(crate::old_parser::ops::vm::VmOp::CondBr));
                    if let Some(c) = cond {
                        cbr.srcs.push(slot(c));
                    }
                    fixups.push((code.len(), then_idx));
                    cbr.target = Some(Pc(0));
                    code.push(cbr);
                    if next_bidx != Some(else_idx) {
                        let mut br = VmInsn::new(InsnOp::Vm(crate::old_parser::ops::vm::VmOp::Br));
                        fixups.push((code.len(), else_idx));
                        br.target = Some(Pc(0));
                        code.push(br);
                    }
                }
                (None, other) => {
                    panic!("lower_function: unhandled terminator `{other}` (switch = later stage)")
                }
            }
        }
    }

    // ── 4. Backpatch branch targets: block index → start Pc ───────────────────
    for (ci, bidx) in fixups {
        code[ci].target = block_start[bidx];
    }

    VmFunction {
        name,
        code,
        num_slots,
        const_pool,
        params,
        line_table,
    }
}
