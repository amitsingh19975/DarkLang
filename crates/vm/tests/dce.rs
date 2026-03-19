use std::{cell::RefCell, sync::Arc};

use dark_lang_vm::{
    ids::TypeId,
    jit::{
        func_analysis::FuncAnalysis,
        func_id::FuncId,
        hir::{BinOp, BlockId, CallTarget, HirFunc, HirModule, HirNode, HirOp},
        passes::{
            dce::DcePass,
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
fn ctx(m: Arc<RefCell<HirModule<'_>>>) -> PassContext<'_> {
    PassContext {
        module: m,
        opt_level: OptLevel::Debug,
        fast_math: false,
    }
}

fn run(f: FuncId, m: &Arc<RefCell<HirModule>>) -> bool {
    let mut a = FuncAnalysis::new();
    DcePass.run(f, &mut a, &ctx(m.clone())).changed
}

/// Count how many nodes in the function have a given op discriminant.
fn count_op(f: &HirFunc, pred: impl Fn(&HirOp) -> bool) -> usize {
    f.all_used_nodes().filter(|(_, n)| pred(&n.op)).count()
}

fn has_node(f: &HirFunc, pred: impl Fn(&HirOp) -> bool) -> bool {
    count_op(f, pred) > 0
}

// ── basic: dead const with no uses is removed ─────────────────────────────
//
// %0 = const 42   ← no uses, dead
// %1 = const 1
// ret i32 %1
#[test]
fn dead_const_removed() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    f.const_val(e, TypeId::I32, ConstVal::Int(42)); // dead
    let c1 = f.const_val(e, TypeId::I32, ConstVal::Int(1));
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [c1]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    // Only the live const(1) and the ret should remain.
    assert_eq!(count_op(&f, |op| matches!(op, HirOp::Const(_))), 1);
}

// ── dead binop chain ──────────────────────────────────────────────────────
//
// %0 = const 3
// %1 = const 4
// %2 = add %0, %1   ← dead (result unused)
// %3 = const 1
// ret i32 %3
#[test]
fn dead_binop_chain_removed() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let c3 = f.const_val(e, TypeId::I32, ConstVal::Int(3));
    let c4 = f.const_val(e, TypeId::I32, ConstVal::Int(4));
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [c3, c4]),
    );
    let c1 = f.const_val(e, TypeId::I32, ConstVal::Int(1));
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [c1]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    // Add and its two dead const inputs should all be gone.
    assert!(!has_node(&f, |op| matches!(op, HirOp::BinOp(_))));
    // const(3) and const(4) are now dead too — DCE chains.
    assert_eq!(
        count_op(&f, |op| matches!(
            op,
            HirOp::Const(ConstVal::Int(3) | ConstVal::Int(4))
        )),
        0
    );
}

// ── Undef tombstone from InstCombine is removed ───────────────────────────
//
// %0 = Undef    ← neutered node left by InstCombine's neuter()
// %1 = const 7
// ret i32 %1
#[test]
fn undef_tombstone_removed() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    // Simulate a neutered node: Const(Undef) with no inputs and no uses.
    f.emit(e, HirNode::new(HirOp::Const(ConstVal::Undef), TypeId::I32));
    let c7 = f.const_val(e, TypeId::I32, ConstVal::Int(7));
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [c7]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    assert!(!has_node(f, |op| matches!(
        op,
        HirOp::Const(ConstVal::Undef)
    )));
}

// ── live nodes are preserved ──────────────────────────────────────────────
//
// %0 = const 3
// %1 = const 5
// %2 = add %0, %1
// ret i32 %2
#[test]
fn live_nodes_not_removed() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let c3 = f.const_val(e, TypeId::I32, ConstVal::Int(3));
    let c5 = f.const_val(e, TypeId::I32, ConstVal::Int(5));
    let add = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [c3, c5]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [add]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    let changed = run(id, &hir);
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    assert!(!changed, "DCE should not remove any live node");
    assert!(has_node(f, |op| matches!(op, HirOp::BinOp(BinOp::Add))));
}

// ── store is never dead (side effect) ────────────────────────────────────
//
// %0 = param ptr
// %1 = const 42
// store i32 %0 <- %1    ← side effect, must survive
// ret
#[test]
fn store_not_removed() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let ptr = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::OPAQUE_PTR));
    let c42 = f.const_val(e, TypeId::I32, ConstVal::Int(42));
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [ptr, c42]),
    );
    f.emit(e, HirNode::new(HirOp::Ret, TypeId::VOID));
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    let changed = run(id, &hir);
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    assert!(!changed, "store must not be removed by DCE");
    assert!(has_node(f, |op| matches!(op, HirOp::Store)));
}

// ── call is never dead (side effect) ─────────────────────────────────────
#[test]
fn call_not_removed() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;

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
    f.emit(e, HirNode::new(HirOp::Ret, TypeId::VOID));
    let mut f2 = func();
    f2.emit(e, HirNode::new(HirOp::Ret, TypeId::VOID));

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    let _ = hir.borrow_mut().add_func(f2);

    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    let changed = run(id, &hir);
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    assert!(!changed, "call must not be removed by DCE");
    assert!(has_node(f, |op| matches!(op, HirOp::Call { .. })));
}

// ── cascade: removing dead node makes its inputs dead too ─────────────────
//
// %0 = const 1    ←  only used by dead add
// %1 = const 2    ←  only used by dead add
// %2 = add %0,%1  ←  dead (result unused)
// ret
//
// After DCE: only the ret remains.
#[test]
fn cascade_removal() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let c1 = f.const_val(e, TypeId::I32, ConstVal::Int(1));
    let c2 = f.const_val(e, TypeId::I32, ConstVal::Int(2));
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [c1, c2]),
    );
    f.emit(e, HirNode::new(HirOp::Ret, TypeId::VOID));
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    assert!(
        !has_node(f, |op| matches!(op, HirOp::Const(_) | HirOp::BinOp(_))),
        "all dead nodes including inputs should cascade away"
    );
}

// ── shared input: dead node should not remove a shared live input ─────────
//
// %0 = const 5           ← used by both dead_add AND ret
// %1 = const 3           ← only used by dead_add
// %2 = add %0, %1        ← dead
// ret i32 %0             ← keeps %0 alive
#[test]
fn shared_input_stays_alive() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let c5 = f.const_val(e, TypeId::I32, ConstVal::Int(5));
    let c3 = f.const_val(e, TypeId::I32, ConstVal::Int(3));
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [c5, c3]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [c5]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    assert!(has_node(f, |op| matches!(
        op,
        HirOp::Const(ConstVal::Int(5))
    )));
    assert!(!has_node(f, |op| matches!(op, HirOp::BinOp(_))));
    assert!(!has_node(f, |op| matches!(
        op,
        HirOp::Const(ConstVal::Int(3))
    )));
}

// ── nothing to remove → reported as unchanged ────────────────────────────
#[test]
fn no_change_reported() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    f.emit(e, HirNode::new(HirOp::Ret, TypeId::VOID));
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(!run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
}

// ── multiple undef tombstones ─────────────────────────────────────────────
#[test]
fn multiple_undef_tombstones_removed() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    for _ in 0..5 {
        f.emit(e, HirNode::new(HirOp::Const(ConstVal::Undef), TypeId::I32));
    }
    let c1 = f.const_val(e, TypeId::I32, ConstVal::Int(1));
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [c1]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(
        count_op(hir.borrow().func_info(id), |op| matches!(
            op,
            HirOp::Const(ConstVal::Undef)
        )),
        0
    );
}
