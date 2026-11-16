//! `.dilm` files with MLIR items: written from a module, read in another MLIR context and run natively.

use std::sync::Arc;

use dark_lang_dil::{
    parser::ir::{
        context::Context as DilContext,
        dilm::{DilmFile, Payload},
    },
    vm::parse_module,
};

use crate::{dilm, frontend, jit, orc::OrcJit};

const LIB: &str = "func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}\n\
    func.func @twice(%a: i64) -> i64 {\n %b = func.call @inc(%a) : (i64) -> i64\n %c = func.call @inc(%b) : (i64) -> i64\n func.return %c : i64\n}\n\
    func.func @unused(%a: i64) -> i64 {\n %t = arith.constant 7 : i64\n %r = arith.muli %a, %t : i64\n func.return %r : i64\n}\n\
    func.func @add<T>(%a: T, %b: T) -> T {\n %s = arith.addi %a, %b : T\n func.return %s : T\n}";

const MAIN: &str = "module @lib {\n func.func private @twice(i64) -> i64\n}\n\
    func.func @go(%n: i64) -> i64 {\n %r = func.call @lib::@twice(%n) : (i64) -> i64\n func.return %r : i64\n}";

fn file() -> DilmFile {
    let ctx = Arc::new(DilContext::new());
    let lib = parse_module(&ctx, LIB, "lib.dil").unwrap();
    let context = jit::context();
    DilmFile::open(dilm::write(&context, &ctx, &lib).unwrap_or_else(|e| panic!("{e}"))).unwrap()
}

#[test]
fn the_functions_of_a_library_are_mlir_items_and_a_generic_one_stays_ir() {
    let file = file();
    let kind = |name: &str| file.item(name).unwrap().payload;
    assert_eq!([kind("inc"), kind("twice"), kind("unused"), kind("add")], [Payload::Mlir, Payload::Mlir, Payload::Mlir, Payload::Ir]);
    assert_eq!(file.payload, Payload::Mlir);
    // what is in an MLIR item is MLIR's bytecode
    assert!(file.item_bytes(file.item("inc").unwrap()).starts_with(b"ML\xefR"));
    // the references are the ones of the IR
    assert_eq!(file.item("twice").unwrap().deps, ["inc"]);
}

#[test]
fn a_program_runs_natively_with_the_items_it_reaches_from_an_mlir_file() {
    let file = file();
    // another MLIR context, as another process would have
    let context = jit::context();
    let compiled = frontend::compile(MAIN).unwrap_or_else(|e| panic!("{e}"));
    let mut main = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
    jit::lower(&context, &mut main).unwrap();
    let orc = OrcJit::new().unwrap();
    orc.add_module(&main, 2).unwrap();
    let mut added = dilm::add_to_jit(&orc, &context, &file, &["twice"], "lib", 2).unwrap();
    added.sort();
    // `twice` and what it calls; not `unused`
    assert_eq!(added, ["inc", "twice"]);
    let go: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("go").unwrap()) };
    assert_eq!(go(5), 7);
    assert_eq!(go(40), 42);
}

const LOOPS: &str = "func.func @sum_to(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n cf.br ^head(%zero, %zero : i64, i64)\n\
    ^head(%i: i64, %acc: i64):\n %done = arith.cmpi sge, %i, %n : i64\n cf.cond_br %done, ^exit(%acc : i64), ^body(%i, %acc : i64, i64)\n\
    ^body(%j: i64, %t: i64):\n %one = arith.constant 1 : i64\n %next = arith.addi %j, %one : i64\n %sum = arith.addi %t, %next : i64\n cf.br ^head(%next, %sum : i64, i64)\n\
    ^exit(%r: i64):\n func.return %r : i64\n}\n\
    func.func @through_memory(%n: i64) -> i64 {\n %i0 = arith.constant 0 : index\n %i1 = arith.constant 1 : index\n %buf = memref.alloca() : memref<2xi64>\n %two = arith.constant 2 : i64\n \
    %m = arith.muli %n, %two : i64\n memref.store %n, %buf[%i0] : memref<2xi64>\n memref.store %m, %buf[%i1] : memref<2xi64>\n \
    %x = memref.load %buf[%i0] : memref<2xi64>\n %y = memref.load %buf[%i1] : memref<2xi64>\n %t = arith.addi %x, %y : i64\n func.return %t : i64\n}";

/// The same library as an IR file (run by the VM) and as an MLIR file (run natively): the build chooses, the answers are the same.
#[test]
fn the_two_kinds_of_file_give_the_same_answers() {
    use dark_lang_dil::{
        parser::ir::dilm::{Roots, write},
        vm::{Value, Vm},
    };
    let lib_ctx = Arc::new(DilContext::new());
    let lib = parse_module(&lib_ctx, LOOPS, "loops.dil").unwrap();
    let ir = DilmFile::open(write(&lib_ctx, &lib).unwrap()).unwrap();
    let mlir = DilmFile::open(dilm::write(&jit::context(), &lib_ctx, &lib).unwrap_or_else(|e| panic!("{e}"))).unwrap();
    // identical index: names, hashes, references
    assert_eq!(
        ir.items().iter().map(|i| (&i.name, i.hash, &i.deps)).collect::<Vec<_>>(),
        mlir.items().iter().map(|i| (&i.name, i.hash, &i.deps)).collect::<Vec<_>>()
    );

    // the IR file, linked into a program the VM runs
    let ctx = Arc::new(DilContext::new());
    let mut main = parse_module(
        &ctx,
        "func.func @go(%n: i64) -> i64 {\n %a = func.call @lib::@sum_to(%n) : (i64) -> i64\n %b = func.call @lib::@through_memory(%a) : (i64) -> i64\n func.return %b : i64\n}",
        "main.dil",
    )
    .unwrap();
    main.link_dilm(&ctx, &ir, "lib", Roots::Referenced).unwrap();
    let vm = Vm::new();
    vm.add_module(ctx, main, "unit").unwrap();

    // the MLIR file, linked into a program the JIT runs
    let context = jit::context();
    let compiled = frontend::compile(
        "module @lib {\n func.func private @sum_to(i64) -> i64\n func.func private @through_memory(i64) -> i64\n}\n\
         func.func @go(%n: i64) -> i64 {\n %a = func.call @lib::@sum_to(%n) : (i64) -> i64\n %b = func.call @lib::@through_memory(%a) : (i64) -> i64\n func.return %b : i64\n}",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let mut main = crate::build::build(&context, &compiled).unwrap();
    jit::lower(&context, &mut main).unwrap();
    let orc = OrcJit::new().unwrap();
    orc.add_module(&main, 2).unwrap();
    dilm::add_to_jit(&orc, &context, &mlir, &["sum_to", "through_memory"], "lib", 2).unwrap();
    let go: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("go").unwrap()) };
    for n in [0, 1, 10, 100] {
        let expected = n * (n + 1) / 2;
        assert_eq!(go(n), expected * 3, "native, n = {n}");
        assert_eq!(vm.call("go", &[Value::Int(n)]), Ok(Value::Int(expected * 3)), "VM, n = {n}");
    }
}
