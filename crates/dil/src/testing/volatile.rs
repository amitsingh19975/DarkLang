//! Volatile loads and stores (`llvm.load %p {volatile}`, `llvm.store %v, %p {volatile}`) survive every pipeline: each one happens, in the
//! order written. No pass removes an unused one, merges two of the same address, forwards a store into one, drops a store another one
//! overwrites, or hoists one out of a loop.

use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use crate::{
    parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::{LOWER, STANDARD, register_standard},
    },
    testing::convert::run,
};

fn after(src: &str, pipeline: &str) -> String {
    let mut c = run(src);
    assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(pipeline, &registry).expect("a known pipeline");
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
    let mut text = String::new();
    crate::parser::ir::dumper::Writer::new(&mut text)
        .write_module(&c.ctx, &c.module)
        .expect("prints");
    assert!(ok, "{}\n{text}", capture.take());
    text
}

/// The pipelines a volatile access must survive: the single passes that move or merge memory accesses, then the standard and the
/// lowering pipelines, which are what the JIT and a debug build run.
fn pipelines() -> Vec<String> {
    vec![
        "gvn".into(),
        "licm".into(),
        "simplify".into(),
        STANDARD.into(),
        format!("{STANDARD}, {LOWER}"),
    ]
}

fn volatile_loads(text: &str) -> usize {
    text.lines()
        .filter(|l| l.contains("llvm.load") && l.contains("volatile"))
        .count()
}

fn volatile_stores(text: &str) -> usize {
    text.lines()
        .filter(|l| l.contains("llvm.store") && l.contains("volatile"))
        .count()
}

#[test]
fn an_unused_volatile_load_is_kept() {
    let src = "func.func @f(%p: !llvm.ptr) {\n %v = llvm.load %p {volatile} : !llvm.ptr -> i32\n func.return\n}";
    for p in pipelines() {
        let text = after(src, &p);
        assert_eq!(volatile_loads(&text), 1, "{p}:\n{text}");
    }
}

#[test]
fn two_volatile_loads_of_one_address_are_not_merged() {
    let src = "func.func @f(%p: !llvm.ptr) -> i32 {\n %a = llvm.load %p {volatile} : !llvm.ptr -> i32\n \
               %b = llvm.load %p {volatile} : !llvm.ptr -> i32\n %c = arith.addi %a, %b : i32\n func.return %c : i32\n}";
    for p in pipelines() {
        let text = after(src, &p);
        assert_eq!(volatile_loads(&text), 2, "{p}:\n{text}");
    }
}

#[test]
fn a_store_is_not_forwarded_into_a_volatile_load() {
    let src = "func.func @f(%p: !llvm.ptr, %x: i32) -> i32 {\n llvm.store %x, %p : i32, !llvm.ptr\n \
               %a = llvm.load %p {volatile} : !llvm.ptr -> i32\n func.return %a : i32\n}";
    for p in pipelines() {
        let text = after(src, &p);
        assert_eq!(volatile_loads(&text), 1, "{p}:\n{text}");
    }
}

#[test]
fn a_volatile_store_overwritten_by_another_is_kept() {
    let src = "func.func @f(%p: !llvm.ptr, %x: i32, %y: i32) {\n llvm.store %x, %p {volatile} : i32, !llvm.ptr\n \
               llvm.store %y, %p {volatile} : i32, !llvm.ptr\n func.return\n}";
    for p in pipelines() {
        let text = after(src, &p);
        assert_eq!(volatile_stores(&text), 2, "{p}:\n{text}");
    }
}

#[test]
fn a_volatile_load_is_not_hoisted_out_of_a_loop() {
    // the address is the same every iteration; a plain load could move to the preheader, a volatile one must run each time
    let src = "func.func @f(%p: !llvm.ptr, %n: index) -> i32 {\n %z = arith.constant 0 : index\n %o = arith.constant 1 : index\n \
               %s0 = arith.constant 0 : i32\n cf.br ^head(%z, %s0 : index, i32)\n^head(%i: index, %s: i32):\n \
               %c = arith.cmpi ult, %i, %n : index\n cf.cond_br %c, ^body, ^done\n^body:\n \
               %v = llvm.load %p {volatile} : !llvm.ptr -> i32\n %t = arith.addi %s, %v : i32\n %j = arith.addi %i, %o : index\n \
               cf.br ^head(%j, %t : index, i32)\n^done:\n func.return %s : i32\n}";
    for p in pipelines() {
        let text = after(src, &p);
        assert_eq!(volatile_loads(&text), 1, "{p}:\n{text}");
        // still inside the loop: after the block that tests the condition, not before the first branch
        let load = text.find("llvm.load").expect("the load is there");
        let first_branch = text.find("cf.br").unwrap_or(0);
        assert!(load > first_branch, "{p}: the load moved out of the loop:\n{text}");
    }
}
