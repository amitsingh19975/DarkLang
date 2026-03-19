use std::{cell::RefCell, sync::Arc};

use dark_lang_vm::{
    ids::TypeId,
    jit::{
        func_analysis::FuncAnalysis,
        func_id::FuncId,
        hir::{BinOp, BlockId, CallTarget, HirFunc, HirModule, HirNode, HirOp},
        passes::{
            gvn::GvnPass,
            pass::{FuncPass, OptLevel, PassContext},
        },
        print::HirPrinter,
        value::ConstVal,
    },
    module::Module,
};

fn module() -> Module {
    Module::new()
}
fn func() -> HirFunc {
    HirFunc::new()
}
fn ctx<'a>(m: Arc<RefCell<HirModule<'a>>>) -> PassContext<'a> {
    PassContext {
        module: m,
        opt_level: OptLevel::Release,
        fast_math: false,
    }
}

fn run(f: FuncId, m: &Arc<RefCell<HirModule<'_>>>) -> bool {
    let mut a = FuncAnalysis::new();
    GvnPass.run(f, &mut a, &ctx(m.clone())).changed
}

// ── same block: duplicate add is eliminated ────────────────────────────────
//
// %r1 = add %a, %b
// %r2 = add %a, %b   ← redundant
// %r3 = add %r1, %r2 ← should become add %r1, %r1
#[test]
fn duplicate_add_same_block() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let b = f.emit(e, HirNode::new(HirOp::Param(1), TypeId::I32));
    let r1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, b]),
    );
    let r2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, b]),
    );
    let r3 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [r1, r2]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r3]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    let r3_node = f.node(r3);
    assert_eq!(
        r3_node.inputs[0], r3_node.inputs[1],
        "r2 should be replaced by r1, both inputs of r3 equal"
    );
}

// ── commutative: (a+b) == (b+a) ───────────────────────────────────────────
#[test]
fn commutative_add_recognised() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let b = f.emit(e, HirNode::new(HirOp::Param(1), TypeId::I32));
    let r1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, b]),
    );
    let r2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [b, a]),
    );
    let r3 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [r1, r2]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r3]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    let r3_node = f.node(r3);
    assert_eq!(r3_node.inputs[0], r3_node.inputs[1]);
}

// ── non-commutative: (a-b) != (b-a) ───────────────────────────────────────
#[test]
fn non_commutative_sub_not_merged() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let b = f.emit(e, HirNode::new(HirOp::Param(1), TypeId::I32));
    let r1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Sub), TypeId::I32, [a, b]),
    );
    let r2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Sub), TypeId::I32, [b, a]),
    );
    let r3 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [r1, r2]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r3]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    let changed = run(id, &hir);
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(
        !changed,
        "a-b and b-a are distinct, GVN must not merge them"
    );
}

// ── cross-block: computation in dominator is reused in dominated block ─────
//
// entry:   %r1 = add %a, %b; branch cond → then, else
// then:    %r2 = add %a, %b   ← dominated by entry, redundant
//          ret %r2
// else:    ret %a
#[test]
fn cross_block_dom() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let then = f.push_block_labelled("then");
    let else_ = f.push_block_labelled("else");

    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let b = f.emit(e, HirNode::new(HirOp::Param(1), TypeId::I32));
    let cond = f.emit(e, HirNode::new(HirOp::Param(2), TypeId::BOOL));
    let r1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, b]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Branch { t: then, f: else_ }, TypeId::VOID, [cond]),
    );
    let r2 = f.emit(
        then,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, b]),
    );
    f.emit(
        then,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r2]),
    );
    f.emit(
        else_,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [a]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    let then_ret = f
        .block(then)
        .insts
        .iter()
        .find(|&&id| matches!(f.node(id).op, HirOp::Ret))
        .copied()
        .unwrap();
    assert_eq!(
        f.node(then_ret).inputs[0],
        r1,
        "r2 in dominated block must be replaced by r1 from dominator"
    );
}

// ── sibling blocks: computation in one branch not reused in sibling ────────
//
// entry: branch cond → then, else
// then:  %r1 = add %a, %b; ret %r1
// else:  %r2 = add %a, %b; ret %r2   ← NOT dominated by then
#[test]
fn sibling_blocks_not_merged() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let then = f.push_block();
    let else_ = f.push_block();

    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let b = f.emit(e, HirNode::new(HirOp::Param(1), TypeId::I32));
    let cond = f.emit(e, HirNode::new(HirOp::Param(2), TypeId::BOOL));
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Branch { t: then, f: else_ }, TypeId::VOID, [cond]),
    );
    let r1 = f.emit(
        then,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, b]),
    );
    let r2 = f.emit(
        else_,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, b]),
    );
    f.emit(
        then,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r1]),
    );
    f.emit(
        else_,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r2]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    let changed = run(id, &hir);
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(
        !changed,
        "GVN must not merge computations across sibling (non-dominating) blocks"
    );
}

// ── load CSE: two loads from the same pointer with no intervening store ────
#[test]
fn load_cse_no_intervening_store() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let ptr = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::OPAQUE_PTR));
    let v1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Load, TypeId::I32, [ptr]),
    );
    let v2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Load, TypeId::I32, [ptr]),
    );
    let sum = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [v1, v2]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [sum]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    let add_node = f.node(sum);
    assert_eq!(
        add_node.inputs[0], add_node.inputs[1],
        "second load should be CSE'd to first load result"
    );
}

// ── load NOT CSE'd across an aliasing store ───────────────────────────────
#[test]
fn load_not_cse_across_store() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let ptr = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::OPAQUE_PTR));
    let v1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Load, TypeId::I32, [ptr]),
    );
    let c42 = f.const_val(e, TypeId::I32, ConstVal::Int(42));
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [ptr, c42]),
    );
    let v2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Load, TypeId::I32, [ptr]),
    );
    let sum = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [v1, v2]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [sum]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    let changed = run(id, &hir);
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(!changed);
    let m = hir.borrow();
    let f = m.func_info(id);
    let add_node = f.node(sum);
    assert_ne!(
        add_node.inputs[0], add_node.inputs[1],
        "load after aliasing store must not be CSE'd"
    );
}

// ── load NOT CSE'd across a call ──────────────────────────────────────────
#[test]
fn load_not_cse_across_call() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let ptr = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::OPAQUE_PTR));
    let v1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Load, TypeId::I32, [ptr]),
    );
    f.emit(
        e,
        HirNode::new(
            HirOp::Call {
                target: CallTarget::Direct(FuncId::new(1)),
                tail: false,
            },
            TypeId::VOID,
        ),
    );
    let v2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Load, TypeId::I32, [ptr]),
    );
    let sum = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [v1, v2]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [sum]),
    );
    let mut f2 = func();
    f2.emit(e, HirNode::new(HirOp::Ret, TypeId::VOID));

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    let _ = hir.borrow_mut().add_func(f2);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    let changed = run(id, &hir);
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(!changed);
    let m = hir.borrow();
    let f = m.func_info(id);
    let add_node = f.node(sum);
    assert_ne!(
        add_node.inputs[0], add_node.inputs[1],
        "load after call barrier must not be CSE'd"
    );
}

// ── duplicate constants with same value share vn ──────────────────────────
#[test]
fn duplicate_constants_same_vn() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let c1 = f.const_val(e, TypeId::I32, ConstVal::Int(7));
    let c2 = f.const_val(e, TypeId::I32, ConstVal::Int(7));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [c1, c2]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    let add_node = f.node(r);
    assert_eq!(
        add_node.inputs[0], add_node.inputs[1],
        "two const(7) nodes must be deduplicated by GVN"
    );
}
