use std::{cell::RefCell, sync::Arc};

use dark_lang_vm::{
    ids::TypeId,
    jit::{
        func_analysis::FuncAnalysis,
        func_id::FuncId,
        hir::{
            BinOp, BlockId, CallTarget, CmpOp, FuncAttrs, HirFunc, HirModule, HirNode, HirOp,
            InstrAttrs,
        },
        passes::{
            licm::LicmPass,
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
    LicmPass.run(f, &mut a, &ctx(m.clone())).changed
}

// ── basic: invariant binop hoisted out of loop ────────────────────────────
//
// entry:
//   %a = param i32
//   %b = param i32
//   jump loop_header
//
// loop_header:
//   %i = phi(0 @ entry, %i_next @ loop_body)
//   branch (%i <s 10) → loop_body, exit
//
// loop_body:
//   %inv = add %a, %b        ← loop-invariant: a, b defined outside
//   %i_next = add %i, 1
//   jump loop_header
//
// exit: ret %inv
//
// After LICM: %inv hoisted into preheader (or entry).
#[test]
fn invariant_binop_hoisted() {
    let m = module();
    let mut f = func();
    let entry = BlockId::BB_ENTRY;
    let header = f.push_block_labelled("header");
    let body = f.push_block_labelled("body");
    let exit = f.push_block_labelled("exit");

    let a = f.emit(entry, HirNode::new(HirOp::Param(0), TypeId::I32));
    let b = f.emit(entry, HirNode::new(HirOp::Param(1), TypeId::I32));
    f.emit(
        entry,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    let c0 = f.const_val(header, TypeId::I32, ConstVal::Int(0));
    let phi_i = f.phi(header, TypeId::I32);
    let c10 = f.const_val(header, TypeId::I32, ConstVal::Int(10));
    let cond = f.emit(
        header,
        HirNode::with_inputs_static(HirOp::Cmp(CmpOp::Slt), TypeId::BOOL, [phi_i, c10]),
    );
    f.emit(
        header,
        HirNode::with_inputs_static(HirOp::Branch { t: body, f: exit }, TypeId::VOID, [cond]),
    );

    let inv = f.emit(
        body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, b]),
    );
    let c1 = f.const_val(body, TypeId::I32, ConstVal::Int(1));
    let i_next = f.emit(
        body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [phi_i, c1]),
    );
    f.emit(
        body,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    f.add_phi_input(phi_i, entry, c0);
    f.add_phi_input(phi_i, body, i_next);

    f.emit(
        exit,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [inv]),
    );

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));

    let hm = hir.borrow();
    let func = hm.func_info(id);

    // %inv must no longer be in the loop body.
    assert!(
        !func.block(body).insts.contains(&inv),
        "%inv must have been hoisted out of loop body"
    );

    // %inv must appear in some block that is not the header, body, or exit.
    let hoisted_outside = hm
        .func_info(id)
        .blocks()
        .map(|(i, _)| i)
        .filter(|&bid| bid != header && bid != body && bid != exit)
        .any(|bid| hm.func_info(id).block(bid).insts.contains(&inv));
    let in_entry = hm.func_info(id).block(entry).insts.contains(&inv);
    assert!(
        hoisted_outside || in_entry,
        "%inv must be in a preheader or entry block after hoisting"
    );
}

// ── loop-carried value must NOT be hoisted ────────────────────────────────
//
// loop_body:
//   %i_next = add %i, 1   ← %i is the induction phi — variant
#[test]
fn variant_not_hoisted() {
    let m = module();
    let mut f = func();
    let entry = BlockId::BB_ENTRY;
    let header = f.push_block_labelled("header");
    let body = f.push_block_labelled("body");
    let exit = f.push_block_labelled("exit");

    f.emit(
        entry,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    let c0 = f.const_val(header, TypeId::I32, ConstVal::Int(0));
    let phi_i = f.phi(header, TypeId::I32);
    let c10 = f.const_val(header, TypeId::I32, ConstVal::Int(10));
    let cond = f.emit(
        header,
        HirNode::with_inputs_static(HirOp::Cmp(CmpOp::Slt), TypeId::BOOL, [phi_i, c10]),
    );
    f.emit(
        header,
        HirNode::with_inputs_static(HirOp::Branch { t: body, f: exit }, TypeId::VOID, [cond]),
    );

    let c1 = f.const_val(body, TypeId::I32, ConstVal::Int(1));
    let i_next = f.emit(
        body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [phi_i, c1]),
    );
    f.emit(
        body,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    f.add_phi_input(phi_i, entry, c0);
    f.add_phi_input(phi_i, body, i_next);

    f.emit(exit, HirNode::new(HirOp::Ret, TypeId::VOID));

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    let changed = run(id, &hir);
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));

    assert!(changed, "loop-carried consts except add must be hoisted");
    let hm = hir.borrow();
    assert!(
        hm.func_info(id).block(body).insts.contains(&i_next),
        "%i_next uses phi — must stay in loop body"
    );
}

// ── load blocked by aliasing store must NOT be hoisted ───────────────────
//
// loop_body:
//   store ptr <- val
//   %v = load ptr      ← aliased by the store above
#[test]
fn load_not_hoisted_across_aliasing_store() {
    let m = module();
    let mut f = func();
    let entry = BlockId::BB_ENTRY;
    let header = f.push_block_labelled("header");
    let body = f.push_block_labelled("body");
    let exit = f.push_block_labelled("exit");

    let ptr = f.emit(entry, HirNode::new(HirOp::Param(0), TypeId::OPAQUE_PTR));
    let val = f.emit(entry, HirNode::new(HirOp::Param(1), TypeId::I32));
    f.emit(
        entry,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    let c0 = f.const_val(header, TypeId::I32, ConstVal::Int(0));
    let phi = f.phi(header, TypeId::I32);
    let c10 = f.const_val(header, TypeId::I32, ConstVal::Int(10));
    let cond = f.emit(
        header,
        HirNode::with_inputs_static(HirOp::Cmp(CmpOp::Slt), TypeId::BOOL, [phi, c10]),
    );
    f.emit(
        header,
        HirNode::with_inputs_static(HirOp::Branch { t: body, f: exit }, TypeId::VOID, [cond]),
    );

    f.emit(
        body,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [ptr, val]),
    );
    let load = f.emit(body, {
        let mut n = HirNode::with_inputs_static(HirOp::Load, TypeId::I32, [ptr]);
        n.attrs.insert(InstrAttrs::NO_TRAP);
        n
    });
    let c1 = f.const_val(body, TypeId::I32, ConstVal::Int(1));
    let next = f.emit(
        body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [phi, c1]),
    );
    f.emit(
        body,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    f.add_phi_input(phi, entry, c0);
    f.add_phi_input(phi, body, next);

    f.emit(
        exit,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [load]),
    );

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    let changed = run(id, &hir);
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));

    assert!(
        changed,
        "load consts except aliased by store must be hoisted"
    );
    let hm = hir.borrow();
    assert!(
        hm.func_info(id).block(body).insts.contains(&load),
        "load must remain in loop body"
    );
}

// ── load from non-aliasing pointer IS hoisted ─────────────────────────────
//
// ptr_a and ptr_b are distinct parameters — provably non-aliasing.
// Store through ptr_b, load from ptr_a → load is invariant.
#[test]
fn load_hoisted_when_no_aliasing_store() {
    let m = module();
    let mut f = func();
    let entry = BlockId::BB_ENTRY;
    let header = f.push_block_labelled("header");
    let body = f.push_block_labelled("body");
    let exit = f.push_block_labelled("exit");

    let ptr_a = f.emit(entry, {
        let mut n = HirNode::new(HirOp::Param(0), TypeId::OPAQUE_PTR);
        n.attrs.insert(InstrAttrs::NO_ALIAS);
        n
    });
    let ptr_b = f.emit(entry, {
        let mut n = HirNode::new(HirOp::Param(1), TypeId::OPAQUE_PTR);
        n.attrs.insert(InstrAttrs::NO_ALIAS);
        n
    });
    let val = f.emit(entry, HirNode::new(HirOp::Param(2), TypeId::I32));
    f.emit(
        entry,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    let c0 = f.const_val(header, TypeId::I32, ConstVal::Int(0));
    let phi = f.phi(header, TypeId::I32);
    let c10 = f.const_val(header, TypeId::I32, ConstVal::Int(10));
    let cond = f.emit(
        header,
        HirNode::with_inputs_static(HirOp::Cmp(CmpOp::Slt), TypeId::BOOL, [phi, c10]),
    );
    f.emit(
        header,
        HirNode::with_inputs_static(HirOp::Branch { t: body, f: exit }, TypeId::VOID, [cond]),
    );

    // Store to ptr_b, load from ptr_a — distinct params, non-aliasing.
    f.emit(
        body,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [ptr_b, val]),
    );
    let load = f.emit(body, {
        let mut n = HirNode::with_inputs_static(HirOp::Load, TypeId::I32, [ptr_a]);
        n.attrs.insert(InstrAttrs::NO_TRAP);
        n
    });
    let c1 = f.const_val(body, TypeId::I32, ConstVal::Int(1));
    let next = f.emit(
        body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [phi, c1]),
    );
    f.emit(
        body,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    f.add_phi_input(phi, entry, c0);
    f.add_phi_input(phi, body, next);

    f.emit(
        exit,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [load]),
    );

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));

    let hm = hir.borrow();
    assert!(
        !hm.func_info(id).block(body).insts.contains(&load),
        "load from non-aliasing ptr must be hoisted out of loop body"
    );
}

// ── dependent invariant chain hoisted in correct order ────────────────────
//
// loop_body:
//   %t1 = add %a, %b     ← invariant
//   %t2 = mul %t1, %c    ← invariant, depends on t1
//   %i_next = add %i, %t2
//
// After LICM: both t1 and t2 in preheader, t1 before t2.
#[test]
fn dependent_invariants_hoisted_in_order() {
    let m = module();
    let mut f = func();
    let entry = BlockId::BB_ENTRY;
    let header = f.push_block_labelled("header");
    let body = f.push_block_labelled("body");
    let exit = f.push_block_labelled("exit");

    let a = f.emit(entry, HirNode::new(HirOp::Param(0), TypeId::I32));
    let b = f.emit(entry, HirNode::new(HirOp::Param(1), TypeId::I32));
    let c = f.emit(entry, HirNode::new(HirOp::Param(2), TypeId::I32));
    f.emit(
        entry,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    let c0 = f.const_val(header, TypeId::I32, ConstVal::Int(0));
    let phi = f.phi(header, TypeId::I32);
    let c10 = f.const_val(header, TypeId::I32, ConstVal::Int(10));
    let cond = f.emit(
        header,
        HirNode::with_inputs_static(HirOp::Cmp(CmpOp::Slt), TypeId::BOOL, [phi, c10]),
    );
    f.emit(
        header,
        HirNode::with_inputs_static(HirOp::Branch { t: body, f: exit }, TypeId::VOID, [cond]),
    );

    let t1 = f.emit(
        body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [a, b]),
    );
    let t2 = f.emit(
        body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Mul), TypeId::I32, [t1, c]),
    );
    let i_next = f.emit(
        body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [phi, t2]),
    );
    f.emit(
        body,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    f.add_phi_input(phi, entry, c0);
    f.add_phi_input(phi, body, i_next);

    f.emit(exit, HirNode::new(HirOp::Ret, TypeId::VOID));

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let id = hir.borrow_mut().add_func(f);
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));

    let hm = hir.borrow();
    let func = hm.func_info(id);

    assert!(!func.block(body).insts.contains(&t1), "%t1 must be hoisted");
    assert!(!func.block(body).insts.contains(&t2), "%t2 must be hoisted");

    // Wherever they ended up, t1 must appear before t2.
    for (_, block) in func.blocks() {
        let insts = &block.insts;
        if insts.contains(&t1) && insts.contains(&t2) {
            let pos_t1 = insts.iter().position(|&id| id == t1).unwrap();
            let pos_t2 = insts.iter().position(|&id| id == t2).unwrap();
            assert!(
                pos_t1 < pos_t2,
                "t1 must appear before t2 in the hoisted block"
            );
        }
    }
}

// ── pure call is hoisted out of loop ─────────────────────────────────────
//
// callee: pure fn identity(x: i32) -> i32 { x }
// loop_body:
//   %r = call identity(%a)   ← %a is loop-invariant, callee is PURE
#[test]
fn pure_call_hoisted() {
    let m = module();

    // Build and register a pure callee.
    let mut callee = func();
    let ce = BlockId::BB_ENTRY;
    let cx = callee.emit(ce, HirNode::new(HirOp::Param(0), TypeId::I32));
    callee.emit(
        ce,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [cx]),
    );
    callee.attrs.insert(FuncAttrs::PURE);

    // Build the caller with a loop.
    let mut caller = func();
    let entry = BlockId::BB_ENTRY;
    let header = caller.push_block_labelled("header");
    let body = caller.push_block_labelled("body");
    let exit = caller.push_block_labelled("exit");

    let a = caller.emit(entry, HirNode::new(HirOp::Param(0), TypeId::I32));
    caller.emit(
        entry,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    let c0 = caller.const_val(header, TypeId::I32, ConstVal::Int(0));
    let phi = caller.phi(header, TypeId::I32);
    let c10 = caller.const_val(header, TypeId::I32, ConstVal::Int(10));
    let cond = caller.emit(
        header,
        HirNode::with_inputs_static(HirOp::Cmp(CmpOp::Slt), TypeId::BOOL, [phi, c10]),
    );
    caller.emit(
        header,
        HirNode::with_inputs_static(HirOp::Branch { t: body, f: exit }, TypeId::VOID, [cond]),
    );

    // Register callee first so we have its FuncId.
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let callee_id = hir.borrow_mut().add_func(callee);

    let call = caller.emit(
        body,
        HirNode::with_inputs_static(
            HirOp::Call {
                target: CallTarget::Direct(callee_id),
                tail: false,
            },
            TypeId::I32,
            [a],
        ),
    );
    let c1 = caller.const_val(body, TypeId::I32, ConstVal::Int(1));
    let next = caller.emit(
        body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [phi, c1]),
    );
    caller.emit(
        body,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    caller.add_phi_input(phi, entry, c0);
    caller.add_phi_input(phi, body, next);

    caller.emit(
        exit,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [call]),
    );

    let caller_id = hir.borrow_mut().add_func(caller);

    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(caller_id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));

    let hm = hir.borrow();
    assert!(
        !hm.func_info(caller_id).block(body).insts.contains(&call),
        "pure call must be hoisted out of loop body"
    );
}

#[test]
fn pure_call_loop_dep_args_not_hoisted() {
    let m = module();

    // Build and register a pure callee.
    let mut callee = func();
    let ce = BlockId::BB_ENTRY;
    let cx = callee.emit(ce, HirNode::new(HirOp::Param(0), TypeId::I32));
    callee.emit(
        ce,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [cx]),
    );
    callee.attrs.insert(FuncAttrs::PURE);

    // Build the caller with a loop.
    let mut caller = func();
    let entry = BlockId::BB_ENTRY;
    let header = caller.push_block_labelled("header");
    let body = caller.push_block_labelled("body");
    let exit = caller.push_block_labelled("exit");

    caller.emit(
        entry,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    let c0 = caller.const_val(header, TypeId::I32, ConstVal::Int(0));
    let phi = caller.phi(header, TypeId::I32);
    let c10 = caller.const_val(header, TypeId::I32, ConstVal::Int(10));
    let cond = caller.emit(
        header,
        HirNode::with_inputs_static(HirOp::Cmp(CmpOp::Slt), TypeId::BOOL, [phi, c10]),
    );
    caller.emit(
        header,
        HirNode::with_inputs_static(HirOp::Branch { t: body, f: exit }, TypeId::VOID, [cond]),
    );

    // Register callee first so we have its FuncId.
    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let callee_id = hir.borrow_mut().add_func(callee);

    let call = caller.emit(
        body,
        HirNode::with_inputs_static(
            HirOp::Call {
                target: CallTarget::Direct(callee_id),
                tail: false,
            },
            TypeId::I32,
            [phi],
        ),
    );
    let c1 = caller.const_val(body, TypeId::I32, ConstVal::Int(1));
    let next = caller.emit(
        body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [phi, c1]),
    );
    caller.emit(
        body,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    caller.add_phi_input(phi, entry, c0);
    caller.add_phi_input(phi, body, next);

    caller.emit(
        exit,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [call]),
    );

    let caller_id = hir.borrow_mut().add_func(caller);

    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run(caller_id, &hir));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));

    let hm = hir.borrow();
    assert!(
        hm.func_info(caller_id).block(body).insts.contains(&call),
        "pure call with loop dependent args must not be hoisted out of loop body"
    );
}

// ── impure call is NOT hoisted ────────────────────────────────────────────
#[test]
fn impure_call_not_hoisted() {
    let m = module();

    // Impure callee — no PURE flag.
    let mut callee = func();
    let ce = BlockId::BB_ENTRY;
    callee.emit(ce, HirNode::new(HirOp::Ret, TypeId::VOID));

    let mut caller = func();
    let entry = BlockId::BB_ENTRY;
    let header = caller.push_block_labelled("header");
    let body = caller.push_block_labelled("body");
    let exit = caller.push_block_labelled("exit");

    let a = caller.emit(entry, HirNode::new(HirOp::Param(0), TypeId::I32));
    caller.emit(
        entry,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    let c0 = caller.const_val(header, TypeId::I32, ConstVal::Int(0));
    let phi = caller.phi(header, TypeId::I32);
    let c10 = caller.const_val(header, TypeId::I32, ConstVal::Int(10));
    let cond = caller.emit(
        header,
        HirNode::with_inputs_static(HirOp::Cmp(CmpOp::Slt), TypeId::BOOL, [phi, c10]),
    );
    caller.emit(
        header,
        HirNode::with_inputs_static(HirOp::Branch { t: body, f: exit }, TypeId::VOID, [cond]),
    );

    let hir = Arc::new(RefCell::new(HirModule::new(&m)));
    let callee_id = hir.borrow_mut().add_func(callee);

    let call = caller.emit(
        body,
        HirNode::with_inputs_static(
            HirOp::Call {
                target: CallTarget::Direct(callee_id),
                tail: false,
            },
            TypeId::VOID,
            [a],
        ),
    );
    let c1 = caller.const_val(body, TypeId::I32, ConstVal::Int(1));
    let next = caller.emit(
        body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), TypeId::I32, [phi, c1]),
    );
    caller.emit(
        body,
        HirNode::new(HirOp::Jump { target: header }, TypeId::VOID),
    );

    caller.add_phi_input(phi, entry, c0);
    caller.add_phi_input(phi, body, next);
    caller.emit(exit, HirNode::new(HirOp::Ret, TypeId::VOID));

    let caller_id = hir.borrow_mut().add_func(caller);

    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    let changed = run(caller_id, &hir);
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));

    assert!(changed, "impure consts except for call must not be hoisted");
    let hm = hir.borrow();
    assert!(
        hm.func_info(caller_id).block(body).insts.contains(&call),
        "impure call must remain in loop body"
    );
}

// ── no change on a loop-free function ────────────────────────────────────
#[test]
fn no_change_without_loops() {
    let m = module();
    let mut f = func();
    let e = BlockId::BB_ENTRY;
    let a = f.emit(e, HirNode::new(HirOp::Param(0), TypeId::I32));
    let b = f.emit(e, HirNode::new(HirOp::Param(1), TypeId::I32));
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
    let changed = run(id, &hir);
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(!changed, "loop-free function must not be modified by LICM");
}
