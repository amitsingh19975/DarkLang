use std::{cell::RefCell, sync::Arc};

use dark_lang_vm::{
    function::Function,
    ids::TypeId,
    jit::{
        bc_conv::translate_function,
        func_analysis::FuncAnalysis,
        func_id::FuncId,
        hir::{AllocHint, BinOp, BlockId, CallTarget, CmpOp, HirFunc, HirModule, HirNode, HirOp},
        passes::{
            mem2reg::Mem2RegPass,
            pass::{FuncPass, OptLevel, PassContext},
        },
        print::HirPrinter,
        value::ConstVal,
    },
    module::Module,
    types::TypeDescriptor,
    vm_code,
};

fn make_ctx<'a>(m: &Arc<RefCell<HirModule<'a>>>) -> PassContext<'a> {
    PassContext {
        module: m.clone(),
        opt_level: OptLevel::Debug,
        fast_math: false,
    }
}

fn run_m2r(func: FuncId, ctx: &PassContext) -> bool {
    let mut analysis = FuncAnalysis::new();
    Mem2RegPass::new().run(func, &mut analysis, ctx).changed
}

fn has_mem_ops(func: &HirFunc) -> bool {
    func.blocks()
        .flat_map(|(_, b)| b.insts.iter().map(|i| func.node(*i)))
        .any(|n| {
            matches!(
                n.op,
                HirOp::Alloc { .. } | HirOp::AllocStack { .. } | HirOp::Load | HirOp::Store
            )
        })
}

fn phi_count_in_block(func: &HirFunc, block: BlockId) -> usize {
    func.block(block)
        .insts
        .iter()
        .filter(|&&id| matches!(func.node(id).op, HirOp::Phi))
        .count()
}

#[test]
fn single_block_store_then_load() {
    let mut module = Module::new();
    let i32_ty = TypeId::I32;
    let mut f = Function::new(vec![], i32_ty);

    let p = f.alloc_reg(); // pointer to stack slot
    let v = f.alloc_reg(); // loaded value
    let z = f.zero_reg(); // constant 0

    vm_code! { f;
        alloc_stack p 4 1;
        store i32_ty p <- z;
        load  i32_ty v <- p;
        ret   i32_ty v;
    }

    let id = module.add_function(f);
    let hir = Arc::new(RefCell::new(HirModule::new(&module)));

    let ctx = make_ctx(&hir);
    let fid = translate_function(id, &module, &mut hir.borrow_mut()).expect("must succeed");

    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run_m2r(fid, &ctx));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let hir = m.func_info(fid);

    assert!(!has_mem_ops(&hir), "alloc/store/load should be eliminated");
}

#[test]
fn two_independent_allocas() {
    let mut module = Module::new();
    let i32_ty = TypeId::I32;
    let mut f = Function::new(vec![], i32_ty);
    let x_p = f.alloc_reg();
    let y_p = f.alloc_reg();
    let c3 = f.alloc_reg();
    let c4 = f.alloc_reg();
    let x = f.alloc_reg();
    let y = f.alloc_reg();
    let sum = f.alloc_reg();
    vm_code! { f;
        alloc_stack x_p 4 1;
        alloc_stack y_p 4 1;
        i32_ty c3 int(3);
        i32_ty c4 int(4);
        store  i32_ty x_p <- c3;
        store  i32_ty y_p <- c4;
        load   i32_ty x   <- x_p;
        load   i32_ty y   <- y_p;
        i32_ty sum = x + y;
        ret    i32_ty sum;
    }
    let id = module.add_function(f);
    let hir = Arc::new(RefCell::new(HirModule::new(&module)));
    let ctx = make_ctx(&hir);

    let fid = translate_function(id, &module, &mut hir.borrow_mut()).expect("must succeed");
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run_m2r(fid, &ctx));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let hir = m.func_info(fid);
    assert!(!has_mem_ops(&hir));
}

#[test]
fn double_load_same_slot() {
    let mut module = Module::new();
    let i32_ty = TypeId::I32;
    let mut f = Function::new(vec![], i32_ty);
    let p = f.alloc_reg();
    let c5 = f.alloc_reg();
    let x = f.alloc_reg();
    let y = f.alloc_reg();
    let z = f.alloc_reg();
    vm_code! { f;
        alloc_stack p 4 1;
        i32_ty c5 int(5);
        store  i32_ty p  <- c5;
        load   i32_ty x  <- p;
        load   i32_ty y  <- p;
        i32_ty z = x + y;
        ret    i32_ty z;
    }
    let id = module.add_function(f);
    let hir = Arc::new(RefCell::new(HirModule::new(&module)));
    let ctx = make_ctx(&hir);

    let fid = translate_function(id, &module, &mut hir.borrow_mut()).expect("must succeed");
    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run_m2r(fid, &ctx));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let hir = m.func_info(fid);
    assert!(!has_mem_ops(&hir));
    let add_node = hir
        .all_used_nodes()
        .find(|(_, n)| matches!(n.op, HirOp::BinOp(BinOp::Add)))
        .map(|(_, n)| n)
        .expect("expected Add node");
    assert_eq!(
        add_node.inputs[0], add_node.inputs[1],
        "both loads should resolve to the same const-5 HirId"
    );
}

#[test]
fn diamond_phi_at_merge() {
    let module = Module::new();

    let i32_ty = TypeId::I32;
    let bool_ty = TypeId::BOOL;
    let ptr_ty = TypeId::OPAQUE_PTR;

    let mut hir_fn = HirFunc::new();
    let entry = BlockId::BB_ENTRY;
    let then_b = hir_fn.push_block();
    let else_b = hir_fn.push_block();
    let merge = hir_fn.push_block();

    // entry
    let cond = hir_fn.emit(entry, HirNode::new(HirOp::Param(0), bool_ty));
    let sz = hir_fn.const_val(entry, i32_ty, ConstVal::Int(4));
    let al = hir_fn.const_val(entry, i32_ty, ConstVal::Int(1));
    let p = hir_fn.emit(
        entry,
        HirNode::with_inputs_static(
            HirOp::Alloc {
                hint: AllocHint::Stack,
            },
            ptr_ty,
            [sz, al],
        ),
    );
    let c1 = hir_fn.const_val(entry, i32_ty, ConstVal::Int(1));
    let c2 = hir_fn.const_val(entry, i32_ty, ConstVal::Int(2));
    hir_fn.emit(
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

    // then_b
    hir_fn.emit(
        then_b,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [p, c1]),
    );
    hir_fn.emit(
        then_b,
        HirNode::new(HirOp::Jump { target: merge }, TypeId::VOID),
    );

    // else_b
    hir_fn.emit(
        else_b,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [p, c2]),
    );
    hir_fn.emit(
        else_b,
        HirNode::new(HirOp::Jump { target: merge }, TypeId::VOID),
    );

    // merge
    let load = hir_fn.emit(merge, HirNode::with_inputs_static(HirOp::Load, i32_ty, [p]));
    hir_fn.emit(
        merge,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [load]),
    );

    let hir = Arc::new(RefCell::new(HirModule::new(&module)));
    let ctx = make_ctx(&hir);
    let fid = hir.borrow_mut().add_func(hir_fn);

    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run_m2r(fid, &ctx));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let hir = m.func_info(fid);

    assert!(!has_mem_ops(&hir));
    assert_eq!(
        phi_count_in_block(&hir, merge),
        1,
        "expected phi(c1, c2) at merge"
    );
}

#[test]
fn partial_def_produces_undef_phi() {
    let module = Module::new();

    let i32_ty = TypeId::I32;
    let bool_ty = TypeId::BOOL;
    let ptr_ty = TypeId::OPAQUE_PTR;

    let mut hir_fn = HirFunc::new();
    let entry = BlockId::BB_ENTRY;
    let then_b = hir_fn.push_block();
    let merge = hir_fn.push_block();

    // entry
    let cond = hir_fn.emit(entry, HirNode::new(HirOp::Param(0), bool_ty));
    let sz = hir_fn.const_val(entry, i32_ty, ConstVal::Int(4));
    let al = hir_fn.const_val(entry, i32_ty, ConstVal::Int(1));
    let p = hir_fn.emit(
        entry,
        HirNode::with_inputs_static(
            HirOp::Alloc {
                hint: AllocHint::Stack,
            },
            ptr_ty,
            [sz, al],
        ),
    );
    hir_fn.emit(
        entry,
        HirNode::with_inputs_static(
            HirOp::Branch {
                t: then_b,
                f: merge,
            },
            TypeId::VOID,
            [cond],
        ),
    );

    // then_b
    let c7 = hir_fn.const_val(then_b, i32_ty, ConstVal::Int(7));
    hir_fn.emit(
        then_b,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [p, c7]),
    );
    hir_fn.emit(
        then_b,
        HirNode::new(HirOp::Jump { target: merge }, TypeId::VOID),
    );

    // merge
    let load = hir_fn.emit(merge, HirNode::with_inputs_static(HirOp::Load, i32_ty, [p]));
    hir_fn.emit(
        merge,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [load]),
    );

    let hir = Arc::new(RefCell::new(HirModule::new(&module)));
    let ctx = make_ctx(&hir);
    let fid = hir.borrow_mut().add_func(hir_fn);

    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run_m2r(fid, &ctx));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let hir = m.func_info(fid);

    assert!(!has_mem_ops(&hir));
    assert_eq!(
        phi_count_in_block(&hir, merge),
        1,
        "expected phi(7, Undef) at merge"
    );
}

#[test]
fn loop_accumulator_two_phis() {
    let module = Module::new();

    let i32_ty = TypeId::I32;
    let ptr_ty = TypeId::OPAQUE_PTR;

    let mut hir_fn = HirFunc::new();
    let entry = BlockId::BB_ENTRY;
    let loop_top = hir_fn.push_block();
    let loop_body = hir_fn.push_block();
    let done = hir_fn.push_block();

    // entry
    let n = hir_fn.emit(entry, HirNode::new(HirOp::Param(0), i32_ty));
    let sz = hir_fn.const_val(entry, i32_ty, ConstVal::Int(4));
    let al = hir_fn.const_val(entry, i32_ty, ConstVal::Int(1));
    let acc_p = hir_fn.emit(
        entry,
        HirNode::with_inputs_static(
            HirOp::Alloc {
                hint: AllocHint::Stack,
            },
            ptr_ty,
            [sz, al],
        ),
    );
    let i_p = hir_fn.emit(
        entry,
        HirNode::with_inputs_static(
            HirOp::Alloc {
                hint: AllocHint::Stack,
            },
            ptr_ty,
            [sz, al],
        ),
    );
    let zero = hir_fn.const_val(entry, i32_ty, ConstVal::Int(0));
    hir_fn.emit(
        entry,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [acc_p, zero]),
    );
    hir_fn.emit(
        entry,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [i_p, zero]),
    );
    hir_fn.emit(
        entry,
        HirNode::new(HirOp::Jump { target: loop_top }, TypeId::VOID),
    );

    // loop_top
    let cur_i = hir_fn.emit(
        loop_top,
        HirNode::with_inputs_static(HirOp::Load, i32_ty, [i_p]),
    );
    let cond = hir_fn.emit(
        loop_top,
        HirNode::with_inputs_static(HirOp::Cmp(CmpOp::Slt), TypeId::BOOL, [cur_i, n]),
    );
    hir_fn.emit(
        loop_top,
        HirNode::with_inputs_static(
            HirOp::Branch {
                t: loop_body,
                f: done,
            },
            TypeId::VOID,
            [cond],
        ),
    );

    // loop_body
    let one = hir_fn.const_val(loop_body, i32_ty, ConstVal::Int(1));
    let cur_acc = hir_fn.emit(
        loop_body,
        HirNode::with_inputs_static(HirOp::Load, i32_ty, [acc_p]),
    );
    let new_acc = hir_fn.emit(
        loop_body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), i32_ty, [cur_acc, cur_i]),
    );
    let new_i = hir_fn.emit(
        loop_body,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), i32_ty, [cur_i, one]),
    );
    hir_fn.emit(
        loop_body,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [acc_p, new_acc]),
    );
    hir_fn.emit(
        loop_body,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [i_p, new_i]),
    );
    hir_fn.emit(
        loop_body,
        HirNode::new(HirOp::Jump { target: loop_top }, TypeId::VOID),
    );

    // done
    let result = hir_fn.emit(
        done,
        HirNode::with_inputs_static(HirOp::Load, i32_ty, [acc_p]),
    );
    hir_fn.emit(
        done,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [result]),
    );

    let hir = Arc::new(RefCell::new(HirModule::new(&module)));
    let ctx = make_ctx(&hir);
    let fid = hir.borrow_mut().add_func(hir_fn);

    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run_m2r(fid, &ctx));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let hir = m.func_info(fid);
    assert!(!has_mem_ops(&hir));
    assert_eq!(
        phi_count_in_block(&hir, loop_top),
        2,
        "expected 2 phis in loop_top (acc and i)"
    );
}

#[test]
fn loop_restore() {
    let module = Module::new();

    let i32_ty = TypeId::I32;
    let ptr_ty = TypeId::OPAQUE_PTR;

    let mut hir_fn = HirFunc::new();
    let entry = BlockId::BB_ENTRY;
    let loop_top = hir_fn.push_block();
    let exit_b = hir_fn.push_block();

    // entry
    let sz = hir_fn.const_val(entry, i32_ty, ConstVal::Int(4));
    let al = hir_fn.const_val(entry, i32_ty, ConstVal::Int(1));
    let p = hir_fn.emit(
        entry,
        HirNode::with_inputs_static(
            HirOp::Alloc {
                hint: AllocHint::Stack,
            },
            ptr_ty,
            [sz, al],
        ),
    );
    let zero = hir_fn.const_val(entry, i32_ty, ConstVal::Int(0));
    hir_fn.emit(
        entry,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [p, zero]),
    );
    hir_fn.emit(
        entry,
        HirNode::new(HirOp::Jump { target: loop_top }, TypeId::VOID),
    );

    // loop_top
    let one = hir_fn.const_val(loop_top, i32_ty, ConstVal::Int(1));
    let ten = hir_fn.const_val(loop_top, i32_ty, ConstVal::Int(10));
    let v = hir_fn.emit(
        loop_top,
        HirNode::with_inputs_static(HirOp::Load, i32_ty, [p]),
    );
    let v2 = hir_fn.emit(
        loop_top,
        HirNode::with_inputs_static(HirOp::BinOp(BinOp::Add), i32_ty, [v, one]),
    );
    hir_fn.emit(
        loop_top,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [p, v2]),
    );
    let cond = hir_fn.emit(
        loop_top,
        HirNode::with_inputs_static(HirOp::Cmp(CmpOp::Slt), TypeId::BOOL, [v2, ten]),
    );
    hir_fn.emit(
        loop_top,
        HirNode::with_inputs_static(
            HirOp::Branch {
                t: loop_top,
                f: exit_b,
            },
            TypeId::VOID,
            [cond],
        ),
    );

    // exit_b
    let result = hir_fn.emit(
        exit_b,
        HirNode::with_inputs_static(HirOp::Load, i32_ty, [p]),
    );
    hir_fn.emit(
        exit_b,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [result]),
    );

    let hir = Arc::new(RefCell::new(HirModule::new(&module)));
    let ctx = make_ctx(&hir);
    let fid = hir.borrow_mut().add_func(hir_fn);

    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(run_m2r(fid, &ctx));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let hir = m.func_info(fid);
    assert!(!has_mem_ops(&hir));
    assert_eq!(
        phi_count_in_block(&hir, loop_top),
        1,
        "expected 1 phi in loop_top for the induction variable"
    );
}

#[test]
fn escaping_alloc_not_promoted() {
    let mut module = Module::new();
    let i32_ty = TypeId::I32;
    let ptr_ty = TypeId::OPAQUE_PTR;
    let scanf = module.get_or_create_extern_symbol(
        "libc.dylib:scanf",
        vec![TypeDescriptor::pointer(TypeId::U8)],
        TypeDescriptor::I32,
    );

    let mut hir_fn = HirFunc::new();
    let entry = BlockId::BB_ENTRY;

    let sz = hir_fn.const_val(entry, i32_ty, ConstVal::Int(4));
    let al = hir_fn.const_val(entry, i32_ty, ConstVal::Int(1));
    let p = hir_fn.emit(
        entry,
        HirNode::with_inputs_static(
            HirOp::Alloc {
                hint: AllocHint::Stack,
            },
            ptr_ty,
            [sz, al],
        ),
    );
    let c99 = hir_fn.const_val(entry, i32_ty, ConstVal::Int(99));
    hir_fn.emit(
        entry,
        HirNode::with_inputs_static(HirOp::Store, TypeId::VOID, [p, c99]),
    );
    // p passed as argument → escapes
    hir_fn.emit(
        entry,
        HirNode::with_inputs_static(
            HirOp::Call {
                target: CallTarget::Ffi {
                    sym: scanf,
                    cc: dark_lang_vm::ops::CallingConv::C,
                },
                tail: false,
            },
            i32_ty,
            [p],
        ),
    );
    let v = hir_fn.emit(entry, HirNode::with_inputs_static(HirOp::Load, i32_ty, [p]));
    hir_fn.emit(
        entry,
        HirNode::with_inputs_static(HirOp::Ret, TypeId::VOID, [v]),
    );

    let hir = Arc::new(RefCell::new(HirModule::new(&module)));
    let ctx = make_ctx(&hir);
    let fid = hir.borrow_mut().add_func(hir_fn);

    println!("BEFORE:\n{}\n", HirPrinter::new(&hir.borrow()));
    assert!(!run_m2r(fid, &ctx));
    println!("AFTER:\n{}\n", HirPrinter::new(&hir.borrow()));
    let m = hir.borrow();
    let hir = m.func_info(fid);
    assert!(has_mem_ops(&hir), "escaping alloc must survive mem2reg");
}
