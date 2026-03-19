use std::{cell::RefCell, sync::Arc};

use dark_lang_vm::{
    ids::TypeId,
    jit::{
        func_analysis::FuncAnalysis,
        func_id::FuncId,
        hir::{BlockId, HirFunc, HirModule, HirNode, HirOp},
        passes::{
            pass::{FuncPass, OptLevel, PassContext},
            simply_cfg::SimplifyCfgPass,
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
fn ctx<'a>(m: &Arc<RefCell<HirModule<'a>>>) -> PassContext<'a> {
    PassContext {
        module: m.clone(),
        opt_level: OptLevel::Release,
        fast_math: false,
    }
}

fn run(f: FuncId, m: &Arc<RefCell<HirModule<'_>>>) -> bool {
    let mut a = FuncAnalysis::new();
    SimplifyCfgPass.run(f, &mut a, &ctx(m)).changed
}

fn block_count(f: &HirFunc) -> usize {
    f.blocks().count()
}

// ── 1. Remove unreachable block ───────────────────────────────────────────
//
// entry: jump done
// dead:  ret       ← no predecessor, unreachable
// done:  ret
#[test]
fn removes_unreachable_block() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let dead = f.push_block_labelled("dead");
    let done = f.push_block_labelled("done");

    f.emit(e, HirNode::new(HirOp::Jump { target: done }, TypeId::VOID));
    f.emit(dead, HirNode::new(HirOp::Ret, TypeId::VOID));
    f.emit(done, HirNode::new(HirOp::Ret, TypeId::VOID));

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    // dead block should be gone — only entry and done remain.
    assert_eq!(block_count(&f), 1);
    assert!(f.blocks().all(|(bid, _)| bid != dead));
}

// ── 2. Merge single-predecessor block ────────────────────────────────────
//
// entry: jump body
// body:  ret i32 0    ← single predecessor (entry), merge into entry
#[test]
fn merges_single_pred_block() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let body = f.push_block();

    f.emit(e, HirNode::new(HirOp::Jump { target: body }, TypeId::VOID));
    let c0 = f.const_val(body, TypeId::I32, ConstVal::Int(0));
    f.emit(
        body,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [c0]),
    );

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    // body should have been merged into entry.
    assert_eq!(block_count(&f), 1);
    // The ret must now live in entry.
    let has_ret = f
        .block(e)
        .insts
        .iter()
        .any(|&id| matches!(f.node(id).op, HirOp::Ret));
    assert!(has_ret);
}

// ── 3. Thread empty block ─────────────────────────────────────────────────
//
// entry:  branch cond → then, else
// then:   jump merge       ← empty pass-through (no InstCombine needed)
// else:   jump merge
// merge:  ret
//
// After SimplifyCFG: `then` and `else` are removed, entry branches directly
// to merge (or jump merge after fold_redundant_branches).
#[test]
fn threads_empty_block() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let then = f.push_block();
    let else_ = f.push_block();
    let merge = f.push_block();

    let cond = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::BOOL));
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Branch { t: then, f: else_ }, TypeId::VOID, [cond]),
    );
    f.emit(
        then,
        HirNode::new(HirOp::Jump { target: merge }, TypeId::VOID),
    );
    f.emit(
        else_,
        HirNode::new(HirOp::Jump { target: merge }, TypeId::VOID),
    );
    f.emit(merge, HirNode::new(HirOp::Ret, TypeId::VOID));

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    // Both empty blocks should have been threaded away.
    assert!(f.blocks().all(|(bid, _)| bid != then && bid != else_));
}

// ── 4. Fold redundant branch ──────────────────────────────────────────────
//
// entry: branch cond → merge, merge
// merge: ret
#[test]
fn folds_redundant_branch() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let merge = f.push_block();

    let cond = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::BOOL));
    let br = f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Branch { t: merge, f: merge }, TypeId::VOID, [cond]),
    );
    f.emit(merge, HirNode::new(HirOp::Ret, TypeId::VOID));

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    assert!(matches!(f.node(br).op, HirOp::Jump { target } if target == merge));
}

// ── 5a. Trivial phi — all same inputs ─────────────────────────────────────
//
// entry: branch cond → then, else
// then:  jump merge
// else:  jump merge
// merge: %v = phi(c5 @ then, c5 @ else)   ← all same
//        ret %v
#[test]
fn trivial_phi_all_same() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let then = f.push_block();
    let else_ = f.push_block();
    let merge = f.push_block();

    let cond = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::BOOL));
    let c5 = f.const_val(e, TypeId::I32, ConstVal::Int(5));
    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Branch { t: then, f: else_ }, TypeId::VOID, [cond]),
    );
    f.emit(
        then,
        HirNode::new(HirOp::Jump { target: merge }, TypeId::VOID),
    );
    f.emit(
        else_,
        HirNode::new(HirOp::Jump { target: merge }, TypeId::VOID),
    );

    let phi = f.phi(merge, TypeId::I32);
    f.add_phi_input(phi, then, c5);
    f.add_phi_input(phi, else_, c5);
    f.emit(
        merge,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [phi]),
    );

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    // Phi should be eliminated; ret should use c5 directly.
    let ret_id = f
        .block(merge)
        .insts
        .iter()
        .chain(f.block(e).insts.iter()) // merge may have been merged into e
        .find(|&&id| matches!(f.node(id).op, HirOp::Ret))
        .copied()
        .unwrap();
    let ret_input = f.node(ret_id).inputs[0];
    // ret_input must not be a Phi.
    assert!(
        !matches!(f.node(ret_input).op, HirOp::Phi),
        "phi should have been simplified away"
    );
}

// ── 5b. Trivial phi — single predecessor ──────────────────────────────────
//
// entry: jump body
// body:  %v = phi(c7 @ entry)   ← single input
//        ret %v
#[test]
fn trivial_phi_single_pred() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let body = f.push_block();

    let c7 = f.const_val(e, TypeId::I32, ConstVal::Int(7));
    f.emit(e, HirNode::new(HirOp::Jump { target: body }, TypeId::VOID));

    let phi = f.phi(body, TypeId::I32);
    f.add_phi_input(phi, e, c7);
    f.emit(
        body,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [phi]),
    );

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    // Phi gone — result feeds from c7 (possibly via block merge).
    let has_phi = f.all_used_nodes().any(|(_, n)| matches!(n.op, HirOp::Phi));
    assert!(!has_phi, "trivial single-input phi must be eliminated");
}

// ── pipeline: InstCombine const-branch + SimplifyCFG ─────────────────────
//
// Simulates the full pipeline outcome:
//   entry: branch true → then, else   (InstCombine → jump then)
//   then:  ret i32 1
//   else:  ret i32 2
//
// After InstCombine: branch → jump then.
// After SimplifyCFG: else removed, then merged into entry.
#[test]
fn pipeline_branch_fold_then_simplify() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let then = f.push_block_labelled("then");
    let else_ = f.push_block_labelled("else");

    let _ct = f.const_val(e, TypeId::BOOL, ConstVal::Bool(true));
    // Simulate what InstCombine produces: a Jump (already folded).
    let c1 = f.const_val(then, TypeId::I32, ConstVal::Int(1));
    let c2 = f.const_val(else_, TypeId::I32, ConstVal::Int(2));

    f.emit(
        e,
        HirNode::with_inputs_static(HirOp::Jump { target: then }, TypeId::VOID, []),
    );
    f.emit(
        then,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [c1]),
    );
    f.emit(
        else_,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [c2]),
    );

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let f = m.func_info(id);
    // else_ is unreachable and must be gone.
    assert!(
        f.blocks().all(|(bid, _)| bid != else_),
        "unreachable else block must be removed"
    );
    // then should be merged into entry.
    assert_eq!(block_count(&f), 1);
}

// ── no-op: already minimal CFG ────────────────────────────────────────────
#[test]
fn no_change_on_minimal_cfg() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    f.emit(e, HirNode::new(HirOp::Ret, TypeId::VOID));
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    let changed = run(id, &hir);
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(!changed);
}
