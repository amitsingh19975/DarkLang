use dark_lang_adt::dom_tree::DomTree;
use dark_lang_common::analysis::r#loop::{LoopId, LoopInfo};
use dark_lang_vm::{
    ids::TypeId,
    jit::{func_id::FuncId, hir::*, value::ConstVal},
};

fn jump(f: &mut HirFunc, from: BlockId, to: BlockId) {
    f.emit(from, HirNode::new(HirOp::Jump { target: to }, TypeId::VOID));
}
fn branch(f: &mut HirFunc, cond: HirId, from: BlockId, t: BlockId, fb: BlockId) {
    f.emit(
        from,
        HirNode::with_inputs_static(HirOp::Branch { t, f: fb }, TypeId::VOID, [cond]),
    );
}
fn ret(f: &mut HirFunc, b: BlockId) {
    f.emit(b, HirNode::new(HirOp::Ret, TypeId::VOID));
}

fn make_simple_loop() -> HirFunc {
    let mut f = HirFunc::new_with_id(FuncId::new(0));
    let header = f.push_block_labelled("header");
    let body = f.push_block_labelled("body");
    let exit = f.push_block_labelled("exit");

    let cond = f.const_val(header, TypeId::VOID, ConstVal::Bool(true));

    jump(&mut f, BlockId::BB_ENTRY, header);
    branch(&mut f, cond, header, body, exit);
    jump(&mut f, body, header);
    ret(&mut f, exit);
    f
}

fn make_nested_loops() -> HirFunc {
    let mut f = HirFunc::new_with_id(FuncId::new(0));
    let outer_h = f.push_block_labelled("outer_h");
    let inner_h = f.push_block_labelled("inner_h");
    let inner_body = f.push_block_labelled("inner_body");
    let outer_body = f.push_block_labelled("outer_body");
    let exit = f.push_block_labelled("exit");

    // Each branch block needs its own cond node in that block.
    let cond_outer = f.const_val(outer_h, TypeId::VOID, ConstVal::Bool(true));
    let cond_inner = f.const_val(inner_h, TypeId::VOID, ConstVal::Bool(true));

    jump(&mut f, BlockId::BB_ENTRY, outer_h);
    branch(&mut f, cond_outer, outer_h, inner_h, exit);
    branch(&mut f, cond_inner, inner_h, inner_body, outer_body);
    jump(&mut f, inner_body, inner_h);
    jump(&mut f, outer_body, outer_h);
    ret(&mut f, exit);
    f
}

#[test]
fn simple_loop_detected() {
    let func = make_simple_loop();
    let dt = DomTree::compute(&func);
    let li = LoopInfo::compute(&func, &dt);
    let header = func.get_block_by_label("header").unwrap();

    assert_eq!(li.loops.len(), 1);
    let l = li.get(LoopId::new(0));
    assert_eq!(l.header, header);
    assert_eq!(l.depth, 0);
    assert!(l.parent.is_none());
}

#[test]
fn simple_loop_body_membership() {
    let func = make_simple_loop();
    let dt = DomTree::compute(&func);
    let li = LoopInfo::compute(&func, &dt);
    let header = func.get_block_by_label("header").unwrap();
    let body = func.get_block_by_label("body").unwrap();
    let exit = func.get_block_by_label("exit").unwrap();

    assert!(li.is_in_loop(header));
    assert!(li.is_in_loop(body));
    assert!(!li.is_in_loop(exit));
    assert!(!li.is_in_loop(BlockId::BB_ENTRY));
}

#[test]
fn loop_depth_for_block() {
    let func = make_simple_loop();
    let dt = DomTree::compute(&func);
    let li = LoopInfo::compute(&func, &dt);
    let header = func.get_block_by_label("header").unwrap();

    assert_eq!(li.loop_depth(header), 1);
    assert_eq!(li.loop_depth(BlockId::BB_ENTRY), 0);
}

#[test]
fn nested_loops_nesting_tree() {
    let func = make_nested_loops();
    let dt = DomTree::compute(&func);
    let li = LoopInfo::compute(&func, &dt);
    let outer_h = func.get_block_by_label("outer_h").unwrap();
    let inner_h = func.get_block_by_label("inner_h").unwrap();

    assert_eq!(li.loops.len(), 2);

    let outer_id = li.loops().find(|(_, l)| l.header == outer_h).unwrap().0;
    let inner_id = li.loops().find(|(_, l)| l.header == inner_h).unwrap().0;

    assert_eq!(li.get(inner_id).depth, 1);
    assert_eq!(li.get(outer_id).depth, 0);
    assert_eq!(li.get(inner_id).parent, Some(outer_id));
    assert!(li.get(outer_id).children.contains(&inner_id));
}

#[test]
fn nested_loop_depth_for_block() {
    let func = make_nested_loops();
    let dt = DomTree::compute(&func);
    let li = LoopInfo::compute(&func, &dt);
    let outer_h = func.get_block_by_label("outer_h").unwrap();
    let inner_h = func.get_block_by_label("inner_h").unwrap();
    let inner_body = func.get_block_by_label("inner_body").unwrap();
    let outer_body = func.get_block_by_label("outer_body").unwrap();

    // outer_h is in the outer loop only.
    assert_eq!(li.loop_depth(outer_h), 1);
    // inner_h and inner_body are in the inner loop (depth 2).
    assert_eq!(li.loop_depth(inner_h), 2);
    assert_eq!(li.loop_depth(inner_body), 2);
    // outer_body is in the outer loop only.
    assert_eq!(li.loop_depth(outer_body), 1);
}

#[test]
fn is_nested_in() {
    let func = make_nested_loops();
    let dt = DomTree::compute(&func);
    let li = LoopInfo::compute(&func, &dt);
    let outer_h = func.get_block_by_label("outer_h").unwrap();
    let inner_h = func.get_block_by_label("inner_h").unwrap();

    let outer_id = li.loops().find(|(_, l)| l.header == outer_h).unwrap().0;
    let inner_id = li.loops().find(|(_, l)| l.header == inner_h).unwrap().0;

    assert!(li.is_nested_in(inner_id, outer_id));
    assert!(!li.is_nested_in(outer_id, inner_id));
    assert!(li.is_nested_in(outer_id, outer_id)); // same loop
}
