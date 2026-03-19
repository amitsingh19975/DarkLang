use std::{cell::RefCell, sync::Arc};

use dark_lang_vm::{
    ids::TypeId,
    jit::{
        func_analysis::FuncAnalysis,
        func_id::FuncId,
        hir::{BinOp, BlockId, CmpOp, HirFunc, HirId, HirModule, HirNode, HirOp, UnaryOp},
        passes::{
            inst_combine::{InstCombinePass, ReassociatePass},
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
fn strict<'a>(m: &Arc<RefCell<HirModule<'a>>>) -> PassContext<'a> {
    PassContext {
        module: m.clone(),
        opt_level: OptLevel::Release,
        fast_math: false,
    }
}
fn fast<'a>(m: &Arc<RefCell<HirModule<'a>>>) -> PassContext<'a> {
    PassContext {
        module: m.clone(),
        opt_level: OptLevel::Release,
        fast_math: true,
    }
}

fn ret_val(f: &HirFunc) -> HirId {
    let e = BlockId::BB_ENTRY;
    let ret = f
        .block(e)
        .insts
        .iter()
        .find(|&&id| matches!(f.node(id).op, HirOp::Ret))
        .copied()
        .unwrap();
    f.node(ret).inputs[0]
}

fn ret_const(f: &HirFunc) -> ConstVal {
    match &f.node(ret_val(f)).op {
        HirOp::Const(v) => v.clone(),
        op => panic!("expected Const, got {op:?}"),
    }
}

fn pipeline(f: FuncId, ctx: &PassContext) {
    let mut a = FuncAnalysis::new();
    InstCombinePass.run(f, &mut a, ctx);
    ReassociatePass.run(f, &mut a, ctx);
    InstCombinePass.run(f, &mut a, ctx);
}

#[test]
fn fold_3_plus_5() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.const_val(e, TypeId::I32, ConstVal::Int(3));
    let b = f.const_val(e, TypeId::I32, ConstVal::Int(5));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, b]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_const(hir.borrow().func_info(id)), ConstVal::Int(8));
}

#[test]
fn div_by_zero_not_folded() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.const_val(e, TypeId::I32, ConstVal::Int(10));
    let b = f.const_val(e, TypeId::I32, ConstVal::Int(0));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::SDiv), TypeId::I32, [a, b]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(matches!(
        hir.borrow().func_info(id).node(r).op,
        HirOp::BinOp(BinOp::SDiv)
    ));
}

#[test]
fn identity_x_plus_zero() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let c0 = f.const_val(e, TypeId::I32, ConstVal::Int(0));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, c0]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_val(hir.borrow().func_info(id)), a);
}

#[test]
fn identity_zero_plus_x_commutes() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let c0 = f.const_val(e, TypeId::I32, ConstVal::Int(0));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [c0, a]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_val(hir.borrow().func_info(id)), a);
}

#[test]
fn identity_x_mul_one() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let c1 = f.const_val(e, TypeId::I32, ConstVal::Int(1));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Mul), TypeId::I32, [c1, a]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_val(hir.borrow().func_info(id)), a);
}

#[test]
fn absorbing_x_mul_zero() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let c0 = f.const_val(e, TypeId::I32, ConstVal::Int(0));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Mul), TypeId::I32, [a, c0]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_const(hir.borrow().func_info(id)), ConstVal::Int(0));
}

#[test]
fn absorbing_x_and_zero() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let c0 = f.const_val(e, TypeId::I32, ConstVal::Int(0));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::And), TypeId::I32, [a, c0]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_const(hir.borrow().func_info(id)), ConstVal::Int(0));
}

#[test]
fn idempotent_x_xor_x() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Xor), TypeId::I32, [a, a]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_const(hir.borrow().func_info(id)), ConstVal::Int(0));
}

#[test]
fn idempotent_x_and_x() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::And), TypeId::I32, [a, a]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_val(hir.borrow().func_info(id)), a);
}

#[test]
fn nilpotent_x_sub_x() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Sub), TypeId::I32, [a, a]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_const(hir.borrow().func_info(id)), ConstVal::Int(0));
}

#[test]
fn mul_4_becomes_shl_2() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let c4 = f.const_val(e, TypeId::I32, ConstVal::Int(4));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Mul), TypeId::I32, [a, c4]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    let rv = ret_val(f);
    assert!(
        matches!(f.node(rv).op, HirOp::BinOp(BinOp::Shl)),
        "expected Shl"
    );
    let shift = f.node(rv).inputs[1];
    assert_eq!(f.node(shift).op, HirOp::Const(ConstVal::Int(2)));
}

#[test]
fn udiv_8_becomes_lshr_3() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let c8 = f.const_val(e, TypeId::I32, ConstVal::UInt(8));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::UDiv), TypeId::I32, [a, c8]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    let rv = ret_val(f);
    assert!(
        matches!(f.node(rv).op, HirOp::BinOp(BinOp::LShr)),
        "expected LShr"
    );
}

#[test]
fn urem_8_becomes_and_7() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let c8 = f.const_val(e, TypeId::I32, ConstVal::UInt(8));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::URem), TypeId::I32, [a, c8]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    let rv = ret_val(f);
    assert!(
        matches!(f.node(rv).op, HirOp::BinOp(BinOp::And)),
        "expected And"
    );
    let mask = f.node(rv).inputs[1];
    assert_eq!(f.node(mask).op, HirOp::Const(ConstVal::UInt(7)));
}

#[test]
fn double_not_cancels() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let n1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::UnaryOp(UnaryOp::Not), TypeId::I32, [a]),
    );
    let n2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::UnaryOp(UnaryOp::Not), TypeId::I32, [n1]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [n2]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_val(hir.borrow().func_info(id)), a);
}

#[test]
fn cmp_eq_self_is_true() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Cmp(CmpOp::Eq), TypeId::BOOL, [a, a]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_const(hir.borrow().func_info(id)), ConstVal::Bool(true));
}

#[test]
fn cmp_ult_zero_is_false() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let c0 = f.const_val(e, TypeId::I32, ConstVal::Int(0));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Cmp(CmpOp::Ult), TypeId::BOOL, [a, c0]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_const(hir.borrow().func_info(id)), ConstVal::Bool(false));
}

#[test]
fn select_true_picks_a() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let b = f.emit(e, HirNode::new(HirOp::Param(1), TypeId::I32));
    let ct = f.const_val(e, TypeId::BOOL, ConstVal::Bool(true));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Select, TypeId::I32, [ct, a, b]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_val(hir.borrow().func_info(id)), a);
}

#[test]
fn select_same_inputs() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let c = f.emit(e, HirNode::new(HirOp::Param(1), TypeId::BOOL));
    let r = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Select, TypeId::I32, [c, a, a]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [r]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert_eq!(ret_val(hir.borrow().func_info(id)), a);
}

#[test]
fn const_branch_becomes_jump() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let t = f.push_block();
    let el = f.push_block();
    let ct = f.const_val(e, TypeId::BOOL, ConstVal::Bool(true));
    let br = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Branch { t, f: el }, TypeId::VOID, [ct]),
    );
    f.emit(t, HirNode::new(HirOp::Ret, TypeId::VOID));
    f.emit(el, HirNode::new(HirOp::Ret, TypeId::VOID));
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(matches!(
        hir.borrow().func_info(id).node(br).op,
        HirOp::Jump { target } if target == t
    ));
}

// (a + 3) + 5 → a + 8
#[test]
fn reassoc_two_level() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let c3 = f.const_val(e, TypeId::I32, ConstVal::Int(3));
    let c5 = f.const_val(e, TypeId::I32, ConstVal::Int(5));
    let t1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, c3]),
    );
    let t2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [t1, c5]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [t2]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    let node = f.node(t2);
    let other = if node.inputs[0] == a {
        node.inputs[1]
    } else {
        node.inputs[0]
    };
    assert_eq!(f.node(other).op, HirOp::Const(ConstVal::Int(8)));
}

// ((a + 1) + 2) + 3 → a + 6
#[test]
fn reassoc_three_consts() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let c1 = f.const_val(e, TypeId::I32, ConstVal::Int(1));
    let c2 = f.const_val(e, TypeId::I32, ConstVal::Int(2));
    let c3 = f.const_val(e, TypeId::I32, ConstVal::Int(3));
    let t1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, c1]),
    );
    let t2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [t1, c2]),
    );
    let t3 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [t2, c3]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [t3]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    let node = f.node(t3);
    let other = if node.inputs[0] == a {
        node.inputs[1]
    } else {
        node.inputs[0]
    };
    assert_eq!(
        f.node(other).op,
        HirOp::Const(ConstVal::Int(6)),
        "three consts must merge to 6 in a single reassociate pass"
    );
}

// (a+1) + (b+2) → (a+b) + 3
#[test]
fn reassoc_two_vars_two_consts() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let b = f.emit(e, HirNode::new(HirOp::Param(1), TypeId::I32));
    let c1 = f.const_val(e, TypeId::I32, ConstVal::Int(1));
    let c2 = f.const_val(e, TypeId::I32, ConstVal::Int(2));
    let t1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, c1]),
    );
    let t2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [b, c2]),
    );
    let t3 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [t1, t2]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [t3]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    let node = f.node(t3);
    let has_3 = node
        .inputs
        .iter()
        .any(|&id| matches!(f.node(id).op, HirOp::Const(ConstVal::Int(3))));
    assert!(has_3, "constants 1 and 2 should merge to 3");
}

// Sub is not commutative — must not reassociate.
#[test]
fn sub_not_reassociated() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let c3 = f.const_val(e, TypeId::I32, ConstVal::Int(3));
    let c5 = f.const_val(e, TypeId::I32, ConstVal::Int(5));
    let t1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Sub), TypeId::I32, [a, c3]),
    );
    let t2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Sub), TypeId::I32, [t1, c5]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [t2]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    assert!(matches!(f.node(t2).op, HirOp::BinOp(BinOp::Sub)));
    assert!(f.node(t2).inputs.contains(&t1));
}

// FAdd without fast_math must not reassociate.
#[test]
fn float_reassoc_requires_fast_math() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::F32));
    let c1 = f.const_val(e, TypeId::F32, ConstVal::Float(1.0));
    let c2 = f.const_val(e, TypeId::F32, ConstVal::Float(2.0));
    let t1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::FAdd), TypeId::F32, [a, c1]),
    );
    let t2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::FAdd), TypeId::F32, [t1, c2]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [t2]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &strict(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(
        hir.borrow().func_info(id).node(t2).inputs.contains(&t1),
        "without fast_math FAdd must not reassociate"
    );
}

#[test]
fn float_reassoc_with_fast_math() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::F32));
    let c1 = f.const_val(e, TypeId::F32, ConstVal::Float(1.0));
    let c2 = f.const_val(e, TypeId::F32, ConstVal::Float(2.0));
    let t1 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::FAdd), TypeId::F32, [a, c1]),
    );
    let t2 = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::FAdd), TypeId::F32, [t1, c2]),
    );
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [t2]),
    );
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    pipeline(id, &fast(&hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));

    let m = hir.borrow();
    let f = m.func_info(id);
    let node = f.node(t2);
    let other = if node.inputs[0] == a {
        node.inputs[1]
    } else {
        node.inputs[0]
    };
    assert_eq!(f.node(other).op, HirOp::Const(ConstVal::Float(3.0)));
}
