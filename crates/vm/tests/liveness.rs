use dark_lang_common::analysis::liveness::LivenessInfo;
use dark_lang_vm::{
    ids::TypeId,
    jit::{
        func_id::FuncId,
        hir::{BinOp, BlockId, HirFunc, HirLiveness, HirNode, HirOp},
        value::ConstVal,
    },
};

fn func() -> HirFunc {
    HirFunc::new_with_id(FuncId::new(0))
}

// entry: v0=1, v1=2, v2=v0+v1, ret v2
#[test]
fn linear_nothing_live_cross_block() {
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let v0 = f.const_val(e, TypeId::VOID, ConstVal::Int(1));
    let v1 = f.const_val(e, TypeId::VOID, ConstVal::Int(2));
    let v2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::VOID, [v0, v1]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [v2]),
    );

    let li = HirLiveness(LivenessInfo::compute(&f));
    assert!(li.live_in_set(e).next().is_none());
    assert!(li.live_out_set(e).next().is_none());
}

// Diamond: v0 used as φ input from both branches.
// v0 must be live-out of entry, NOT live-in to merge.
#[test]
fn diamond_phi_liveness() {
    let mut f = func();
    let then_b = f.push_block_labelled("then");
    let else_b = f.push_block_labelled("else");
    let merge = f.push_block_labelled("merge");
    let entry = BlockId::BB_ENTRY;

    let v0 = f.const_val(entry, TypeId::VOID, ConstVal::Int(1));
    let cond = f.const_val(entry, TypeId::VOID, ConstVal::Bool(true));
    f.emit(
        entry,
        HirNode::with_inputs_static(
            HirOp::Branch {
                t: then_b,
                f: else_b,
            },
            TypeId::VOID,
            [cond],
        ),
    );
    f.emit(
        then_b,
        HirNode::new(HirOp::Jump { target: merge }, TypeId::VOID),
    );
    f.emit(
        else_b,
        HirNode::new(HirOp::Jump { target: merge }, TypeId::VOID),
    );

    let phi = f.phi(merge, TypeId::VOID);
    f.add_phi_input(phi, then_b, v0);
    f.add_phi_input(phi, else_b, v0);
    f.emit(
        merge,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [phi]),
    );

    let li = HirLiveness(LivenessInfo::compute(&f));

    assert!(li.is_live_out(entry, v0));
    assert!(!li.is_live_in(merge, v0)); // φ consumes it on the edge
    assert!(!li.is_live_out(merge, phi)); // phi only used by ret in same block
}

// Loop: v_iter live through back-edge, v_next NOT live-in to header.
#[test]
fn loop_phi_liveness() {
    let mut f = func();
    let header = f.push_block_labelled("header");
    let body = f.push_block_labelled("body");
    let exit = f.push_block_labelled("exit");
    let entry = BlockId::BB_ENTRY;

    let v_init = f.const_val(entry, TypeId::VOID, ConstVal::Int(0));
    f.emit(
        entry,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    let v_iter = f.phi(header, TypeId::VOID);
    let cond = f.const_val(header, TypeId::VOID, ConstVal::Bool(true));
    f.emit(
        header,
        HirNode::with_inputs_static(HirOp::Branch { t: body, f: exit }, TypeId::VOID, [cond]),
    );

    let one = f.const_val(body, TypeId::VOID, ConstVal::Int(1));
    let v_next = f.emit(
        body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::VOID, [v_iter, one]),
    );
    f.emit(
        body,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    f.add_phi_input(v_iter, entry, v_init);
    f.add_phi_input(v_iter, body, v_next);
    f.emit(
        exit,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [v_iter]),
    );

    let li = HirLiveness(LivenessInfo::compute(&f));

    assert!(li.is_live_out(header, v_iter));
    assert!(li.is_live_in(body, v_iter));
    assert!(li.is_live_in(exit, v_iter));
    assert!(li.is_live_out(body, v_next)); // φ input on back-edge
    assert!(!li.is_live_in(header, v_next)); // φ consumes it on the edge
}
