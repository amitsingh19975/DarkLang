//! `.dilm` files with MLIR items: written from a module, read in another MLIR context and run natively.

use std::sync::Arc;

use dark_lang_common::runtime::Runtime;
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
    func.func @add(%a: !gen.t<0: integer>, %b: !gen.t<0: integer>) -> !gen.t<0: integer> {\n %s = gen.add %a, %b : !gen.t<0: integer>\n func.return %s : !gen.t<0: integer>\n}";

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
    let mut added = dilm::add_to_jit(&orc, &Runtime::new(), &context, &file, &["twice"], "lib", 2).unwrap();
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
    dilm::add_to_jit(&orc, &Runtime::new(), &context, &mlir, &["sum_to", "through_memory"], "lib", 2).unwrap();
    let go: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("go").unwrap()) };
    for n in [0, 1, 10, 100] {
        let expected = n * (n + 1) / 2;
        assert_eq!(go(n), expected * 3, "native, n = {n}");
        assert_eq!(vm.call("go", &[Value::Int(n)]), Ok(Value::Int(expected * 3)), "VM, n = {n}");
    }
}

// MARK: static data

const DATA_LIB: &str = "llvm.mlir.global constant @table(dense<[10, 20, 30, 40]> : tensor<4xi32>) : !llvm.array<4 x i32>\n\
    llvm.mlir.global @counter() : !llvm.array<8 x i8>\n\
    func.func @pick(%i: index) -> i64 {\n %a = llvm.mlir.addressof @table : !llvm.ptr\n %p = llvm.getelementptr %a[%i] : (!llvm.ptr, index) -> !llvm.ptr, i32\n \
    %v = llvm.load %p : !llvm.ptr -> i32\n %w = arith.extsi %v : i32 to i64\n func.return %w : i64\n}\n\
    func.func @second(%i: index) -> i64 {\n %one = arith.constant 1 : index\n %j = arith.addi %i, %one : index\n %a = llvm.mlir.addressof @table : !llvm.ptr\n \
    %p = llvm.getelementptr %a[%j] : (!llvm.ptr, index) -> !llvm.ptr, i32\n %v = llvm.load %p : !llvm.ptr -> i32\n %w = arith.extsi %v : i32 to i64\n func.return %w : i64\n}\n\
    func.func @bump(%n: i64) -> i64 {\n %p = llvm.mlir.addressof @counter : !llvm.ptr\n %v = llvm.load %p : !llvm.ptr -> i64\n %a = arith.addi %v, %n : i64\n \
    llvm.store %a, %p : i64, !llvm.ptr\n func.return %a : i64\n}\n\
    func.func @bump_twice(%n: i64) -> i64 {\n %a = func.call @bump(%n) : (i64) -> i64\n %b = func.call @bump(%n) : (i64) -> i64\n func.return %b : i64\n}";

const STUB_TABLE: &str = "func.func private @pick(index) -> i64\n func.func private @second(index) -> i64\n";
const STUB_COUNTER: &str = "func.func private @bump(i64) -> i64\n func.func private @bump_twice(i64) -> i64\n";

const GO: &str = "func.func @go(%n: i64) -> i64 {\n %i = arith.index_cast %n : i64 to index\n %a = func.call @lib::@pick(%i) : (index) -> i64\n \
    %b = func.call @lib::@second(%i) : (index) -> i64\n %s = arith.addi %a, %b : i64\n func.return %s : i64\n}";

const COUNT: &str = "func.func @count(%n: i64) -> i64 {\n %a = func.call @lib::@bump_twice(%n) : (i64) -> i64\n func.return %a : i64\n}";

fn data_file() -> DilmFile {
    let ctx = Arc::new(DilContext::new());
    let lib = parse_module(&ctx, DATA_LIB, "data.dil").unwrap();
    DilmFile::open(dilm::write(&jit::context(), &ctx, &lib).unwrap_or_else(|e| panic!("{e}"))).unwrap()
}

/// A program (the stub of what it imports, then its own functions) built for the JIT, in `context`.
fn program<'c>(context: &'c melior::Context, stub: &str, body: &str) -> melior::ir::Module<'c> {
    let compiled = frontend::compile(&format!("module @lib {{\n{stub}}}\n{body}")).unwrap_or_else(|e| panic!("{e}"));
    let mut module = crate::build::build(context, &compiled).unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
    jit::lower(context, &mut module).unwrap();
    module
}

/// An `Imports` of the data library, attached to a new JIT.
fn data_imports() -> (Arc<Runtime>, Arc<dilm::Imports>, OrcJit) {
    let runtime = Arc::new(Runtime::new());
    let mut imports = dilm::Imports::new(runtime.clone(), 2);
    imports.add("lib", data_file());
    let imports = Arc::new(imports);
    let orc = OrcJit::new().unwrap();
    imports.attach(&orc);
    (runtime, imports, orc)
}

fn native(orc: &OrcJit, name: &str) -> extern "C" fn(i64) -> i64 {
    unsafe { std::mem::transmute(orc.lookup(name).unwrap()) }
}

#[test]
fn a_global_is_an_item_with_its_initializer() {
    let file = data_file();
    let table = file.item("table").unwrap();
    assert_eq!(table.payload, Payload::Mlir);
    // 10, 20, 30, 40 as i32, in the byte order of the target (the host's)
    let image: Vec<u8> = [10i32, 20, 30, 40].iter().flat_map(|v| v.to_ne_bytes()).collect();
    assert!(file.item_bytes(table).ends_with(&image));
    // the functions that read it refer to it
    assert_eq!(file.item("pick").unwrap().deps, ["table"]);
    assert_eq!(file.item("second").unwrap().deps, ["table"]);
    assert_eq!(file.item("bump_twice").unwrap().deps, ["bump"]);
}

#[test]
fn a_global_read_by_two_functions_is_defined_once_and_run_natively() {
    let context = jit::context();
    let (runtime, imports, orc) = data_imports();
    orc.add_module(&program(&context, STUB_TABLE, GO), 2).unwrap();
    let mut loaded = imports.loaded();
    loaded.sort();
    // the two functions and the one table they share; the counter and what uses it are not read
    assert_eq!(loaded, ["lib::pick", "lib::second", "lib::table"]);
    assert!(matches!(runtime.lookup("lib::table"), Some(dark_lang_common::runtime::Symbol::Data(_))));
    assert!(runtime.lookup("lib::counter").is_none());
    let go = native(&orc, "go");
    assert_eq!([go(0), go(1), go(2)], [30, 50, 70]);
}

#[test]
fn a_mutable_global_is_one_cell_for_every_function_that_uses_it() {
    let context = jit::context();
    let (runtime, imports, orc) = data_imports();
    let body = "func.func @one(%n: i64) -> i64 {\n %a = func.call @lib::@bump(%n) : (i64) -> i64\n func.return %a : i64\n}\n\
        func.func @two(%n: i64) -> i64 {\n %a = func.call @lib::@bump_twice(%n) : (i64) -> i64\n func.return %a : i64\n}";
    orc.add_module(&program(&context, STUB_COUNTER, body), 2).unwrap();
    let (one, two) = (native(&orc, "one"), native(&orc, "two"));
    assert_eq!(one(1), 1);
    assert_eq!(two(10), 21);
    assert_eq!(one(1), 22);
    // the host sees the same bytes
    let Some(dark_lang_common::runtime::Symbol::Data(id)) = runtime.lookup("lib::counter") else { panic!("no counter") };
    assert_eq!(unsafe { (runtime.data_address(id).unwrap() as *const i64).read() }, 22);
    // loaded once each
    let loaded = imports.loaded();
    assert_eq!(loaded.iter().filter(|n| *n == "lib::counter").count(), 1);
    assert_eq!(loaded.iter().filter(|n| *n == "lib::bump").count(), 1);
}

/// The same library as an IR file in the VM gives the same answers as the MLIR file run natively.
#[test]
fn the_data_library_gives_the_same_answers_as_an_ir_file_in_the_vm() {
    use dark_lang_dil::{
        parser::ir::dilm::{Roots, write},
        vm::{Value, Vm},
    };
    let lib_ctx = Arc::new(DilContext::new());
    let lib = parse_module(&lib_ctx, DATA_LIB, "data.dil").unwrap();
    let ir = DilmFile::open(write(&lib_ctx, &lib).unwrap()).unwrap();
    let ctx = Arc::new(DilContext::new());
    let mut main = parse_module(&ctx, &format!("{GO}\n{COUNT}"), "main.dil").unwrap();
    main.link_dilm(&ctx, &ir, "lib", Roots::Referenced).unwrap();
    let vm = Vm::new();
    vm.add_module(ctx, main, "unit").unwrap();

    let context = jit::context();
    let (_runtime, _imports, orc) = data_imports();
    orc.add_module(&program(&context, &format!("{STUB_TABLE}{STUB_COUNTER}"), &format!("{GO}\n{COUNT}")), 2).unwrap();
    let (go, count) = (native(&orc, "go"), native(&orc, "count"));
    for n in [0, 1, 2] {
        assert_eq!(vm.call("go", &[Value::Int(n)]), Ok(Value::Int(go(n))), "go({n})");
    }
    // the counter starts at zero in both
    for n in [1, 5, 7] {
        assert_eq!(vm.call("count", &[Value::Int(n)]), Ok(Value::Int(count(n))), "count({n})");
    }
}

// MARK: lazy read

/// `Imports` of `LIB` (`inc`, `twice`, `unused`, and a generic one that stays IR), attached to a new JIT.
fn lib_imports() -> (Arc<dilm::Imports>, OrcJit) {
    let mut imports = dilm::Imports::new(Arc::new(Runtime::new()), 2);
    imports.add("lib", file());
    let imports = Arc::new(imports);
    let orc = OrcJit::new().unwrap();
    imports.attach(&orc);
    (imports, orc)
}

fn lib_program<'c>(context: &'c melior::Context, stub: &str, body: &str) -> melior::ir::Module<'c> {
    let compiled = frontend::compile(&format!("module @lib {{\n{stub}}}\n{body}")).unwrap_or_else(|e| panic!("{e}"));
    let mut module = crate::build::build(context, &compiled).unwrap();
    jit::lower(context, &mut module).unwrap();
    module
}

#[test]
fn a_program_that_calls_one_item_loads_it_and_what_it_reaches_and_nothing_else() {
    let context = jit::context();
    let (imports, orc) = lib_imports();
    orc.add_module(&lib_program(&context, "func.func private @twice(i64) -> i64\n", "func.func @go(%n: i64) -> i64 {\n %r = func.call @lib::@twice(%n) : (i64) -> i64\n func.return %r : i64\n}"), 2).unwrap();
    assert_eq!(imports.loaded(), ["lib::twice", "lib::inc"]);
    // a second program that names `inc` (already there) and `unused` is not named: nothing is read again
    orc.add_module(&lib_program(&context, "func.func private @inc(i64) -> i64\n", "func.func @other(%n: i64) -> i64 {\n %r = func.call @lib::@inc(%n) : (i64) -> i64\n func.return %r : i64\n}"), 2).unwrap();
    assert_eq!(imports.loaded(), ["lib::twice", "lib::inc"]);
    let go: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("go").unwrap()) };
    let other: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("other").unwrap()) };
    assert_eq!((go(5), other(5)), (7, 6));
    // `lib::unused` was never read, so it is not in the JIT
    assert!(orc.lookup("lib::unused").is_err());
}

/// Several threads (as the tiering thread and the others are) each add a module that names the same items: each item is read once, and every thread's code runs.
#[test]
fn loading_from_several_threads_reads_each_item_once() {
    let (imports, orc) = lib_imports();
    let orc = Arc::new(orc);
    let workers: Vec<_> = (0..8)
        .map(|n| {
            let orc = orc.clone();
            std::thread::spawn(move || {
                let context = jit::context();
                let (callee, stub) = if n % 2 == 0 { ("twice", "func.func private @twice(i64) -> i64\n") } else { ("inc", "func.func private @inc(i64) -> i64\n") };
                let body = format!("func.func @t{n}(%x: i64) -> i64 {{\n %r = func.call @lib::@{callee}(%x) : (i64) -> i64\n func.return %r : i64\n}}");
                orc.add_module(&lib_program(&context, stub, &body), 2).unwrap();
            })
        })
        .collect();
    for w in workers {
        w.join().unwrap();
    }
    let mut loaded = imports.loaded();
    loaded.sort();
    assert_eq!(loaded, ["lib::inc", "lib::twice"]);
    for n in 0..8 {
        let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup(&format!("t{n}")).unwrap()) };
        assert_eq!(f(10), if n % 2 == 0 { 12 } else { 11 }, "t{n}");
    }
}

const MEMREF_LIB: &str = "memref.global @t {constant} : memref<3xi64> = dense<[5, 6, 7]> : tensor<3xi64>\n\
    func.func @at(%i: index) -> i64 {\n %g = memref.get_global @t : memref<3xi64>\n %v = memref.load %g[%i] : memref<3xi64>\n func.return %v : i64\n}\n\
    func.func @last() -> i64 {\n %two = arith.constant 2 : index\n %v = func.call @at(%two) : (index) -> i64\n func.return %v : i64\n}";

#[test]
fn a_memref_global_is_an_item_too() {
    let ctx = Arc::new(DilContext::new());
    let lib = parse_module(&ctx, MEMREF_LIB, "m.dil").unwrap();
    let file = DilmFile::open(dilm::write(&jit::context(), &ctx, &lib).unwrap_or_else(|e| panic!("{e}"))).unwrap();
    assert_eq!(file.item("t").unwrap().payload, Payload::Mlir);
    let runtime = Arc::new(Runtime::new());
    let mut imports = dilm::Imports::new(runtime.clone(), 2);
    imports.add("lib", file);
    let imports = Arc::new(imports);
    let orc = OrcJit::new().unwrap();
    imports.attach(&orc);
    let context = jit::context();
    orc.add_module(&lib_program(&context, "func.func private @last() -> i64\n", "func.func @go() -> i64 {\n %r = func.call @lib::@last() : () -> i64\n func.return %r : i64\n}"), 2).unwrap();
    let go: extern "C" fn() -> i64 = unsafe { std::mem::transmute(orc.lookup("go").unwrap()) };
    assert_eq!(go(), 7);
    assert!(matches!(runtime.lookup("lib::t"), Some(dark_lang_common::runtime::Symbol::Data(_))));
    assert_eq!(imports.loaded().len(), 3);
}

// MARK: machine code in the file

const CALL_TWICE: &str = "func.func @go(%n: i64) -> i64 {\n %r = func.call @lib::@twice(%n) : (i64) -> i64\n func.return %r : i64\n}";

/// `LIB` imported with `objects`, at `level`; a program that calls `twice` is added. Returns the JIT (to count what it did) and the imports.
fn run_twice(objects: Vec<dilm::ObjectArtifact>, level: u8) -> (OrcJit, Arc<dilm::Imports>) {
    let mut imports = dilm::Imports::new(Arc::new(Runtime::new()), level);
    imports.add_with_objects("lib", file(), objects);
    let imports = Arc::new(imports);
    let orc = OrcJit::new().unwrap();
    imports.attach(&orc);
    let context = jit::context();
    orc.add_module(&lib_program(&context, "func.func private @twice(i64) -> i64\n", CALL_TWICE), 2).unwrap();
    let go: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("go").unwrap()) };
    assert_eq!((go(5), go(40)), (7, 42));
    (orc, imports)
}

#[test]
fn an_item_with_machine_code_for_this_host_is_linked_without_running_llvm() {
    let objects = dilm::write_objects(&jit::context(), &file(), "lib", 2).unwrap();
    // a function item has one; the generic one (IR) does not
    let mut items: Vec<_> = objects.iter().map(|o| o.item.as_str()).collect();
    items.sort();
    assert_eq!(items, ["inc", "twice", "unused"]);
    assert!(objects.iter().all(|o| !o.bytes.is_empty()));
    let (orc, imports) = run_twice(objects, 2);
    assert_eq!(imports.loaded(), ["lib::twice", "lib::inc"]);
    // the program went through the pipeline; the two items were linked as they are
    assert_eq!((orc.pipelines_run(), orc.objects_added()), (1, 2));
}

#[test]
fn without_objects_every_item_goes_through_the_pipeline() {
    let (orc, _) = run_twice(Vec::new(), 2);
    assert_eq!((orc.pipelines_run(), orc.objects_added()), (3, 0));
}

#[test]
fn objects_made_at_another_level_are_not_used() {
    let objects = dilm::write_objects(&jit::context(), &file(), "lib", 1).unwrap();
    let (orc, _) = run_twice(objects, 2);
    assert_eq!((orc.pipelines_run(), orc.objects_added()), (3, 0));
}

#[test]
fn objects_of_another_host_or_alias_are_not_used() {
    let objects = dilm::write_objects(&jit::context(), &file(), "lib", 2).unwrap();
    // another triple: the key starts with it
    let foreign: Vec<_> = objects
        .iter()
        .cloned()
        .map(|mut o| {
            o.key.splice(0..0, b"riscv64-unknown-elf".iter().copied());
            o
        })
        .collect();
    let (orc, _) = run_twice(foreign, 2);
    assert_eq!((orc.pipelines_run(), orc.objects_added()), (3, 0));
    // another cpu
    let cpu: Vec<_> = objects
        .iter()
        .cloned()
        .map(|mut o| {
            let text = String::from_utf8(o.key.clone()).unwrap().replacen('|', "|not-a-cpu-", 1);
            o.key = text.into_bytes();
            o
        })
        .collect();
    let (orc, _) = run_twice(cpu, 2);
    assert_eq!((orc.pipelines_run(), orc.objects_added()), (3, 0));
    // made for another alias
    let other = dilm::write_objects(&jit::context(), &file(), "other", 2).unwrap();
    let (orc, _) = run_twice(other, 2);
    assert_eq!((orc.pipelines_run(), orc.objects_added()), (3, 0));
}

#[test]
fn a_library_with_data_runs_from_objects() {
    let context = jit::context();
    let file = data_file();
    let objects = dilm::write_objects(&context, &file, "lib", 2).unwrap();
    // the globals have no machine code
    assert!(objects.iter().all(|o| o.item != "table" && o.item != "counter"));
    let runtime = Arc::new(Runtime::new());
    let mut imports = dilm::Imports::new(runtime, 2);
    imports.add_with_objects("lib", file, objects);
    let imports = Arc::new(imports);
    let orc = OrcJit::new().unwrap();
    imports.attach(&orc);
    orc.add_module(&program(&context, STUB_TABLE, GO), 2).unwrap();
    let go = native(&orc, "go");
    assert_eq!([go(0), go(1), go(2)], [30, 50, 70]);
    assert_eq!((orc.pipelines_run(), orc.objects_added()), (1, 2));
}

/// The machine code is kept in the file itself: the program that imports it links it without compiling.
#[test]
fn the_machine_code_kept_in_the_file_is_linked_without_compiling() {
    use crate::dilm::Imports;
    use dark_lang_common::runtime::Runtime;
    let ctx = Arc::new(DilContext::new());
    let lib = parse_module(&ctx, LIB, "lib.dil").unwrap();
    let context = jit::context();
    let with = DilmFile::open(dilm::write_with_objects(&context, &ctx, &lib, &["lib", "other"], 2).unwrap_or_else(|e| panic!("{e}"))).unwrap();
    // the file holds an object for each function it has as MLIR
    // (one object for each alias the file may be imported as)
    assert!(with.items().iter().filter(|i| i.payload == Payload::Mlir).all(|i| i.artifacts().filter(|(kind, _)| *kind == "object").count() == 2));
    let without = DilmFile::open(dilm::write(&context, &ctx, &lib).unwrap()).unwrap();
    assert!(without.items().iter().all(|i| i.artifacts().all(|(kind, _)| kind != "object")));

    let run = |file: DilmFile| {
        let context = jit::context();
        let compiled = frontend::compile(MAIN).unwrap_or_else(|e| panic!("{e}"));
        let mut main = crate::build::build(&context, &compiled).unwrap();
        jit::lower(&context, &mut main).unwrap();
        let orc = Arc::new(OrcJit::new().unwrap());
        let mut imports = Imports::new(Arc::new(Runtime::new()), 2);
        imports.add("lib", file);
        let imports = Arc::new(imports);
        imports.attach(&orc);
        orc.add_module(&main, 2).unwrap();
        let go: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("go").unwrap()) };
        (go(5), orc.pipelines_run(), orc.objects_added())
    };
    // the program itself is the one pipeline run when the objects are in the file; the two items are compiled when they are not
    assert_eq!(run(with), (7, 1, 2));
    assert_eq!(run(without), (7, 3, 0));
}

/// A program checked by the IR front end sees an MLIR file's functions as declarations (no stub to write) and its generic function as IR, which the
/// program specializes; the machine runs the program with the MLIR items the JIT reads for it.
#[test]
fn a_program_calls_an_mlir_function_and_a_generic_one_of_the_same_file() {
    use crate::dilm::Imports;
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::parser::ir::dilm::{Bodies, Roots};
    let lib_ctx = Arc::new(DilContext::new());
    let lib = parse_module(&lib_ctx, LIB, "lib.dil").unwrap();
    let file = DilmFile::open(dilm::write(&jit::context(), &lib_ctx, &lib).unwrap()).unwrap();

    let ctx = Arc::new(DilContext::new());
    let mut main = parse_module(
        &ctx,
        "func.func @go(%n: i64) -> i64 {\n %a = func.call @lib::@twice(%n) : (i64) -> i64\n %b = func.call @lib::@add(%a, %a) : (i64, i64) -> i64\n func.return %b : i64\n}",
        "main.dil",
    )
    .unwrap();
    let report = main.link_dilm_with(&ctx, &file, "lib", Roots::Referenced, Bodies::GenericsOnly).unwrap_or_else(|e| panic!("{e}"));
    let mut declared = report.declarations.clone();
    declared.sort();
    // (only what the program names: what `twice` itself calls is the JIT's to load)
    assert_eq!(declared, ["twice"]);
    // the generic function came with its body; it is specialized for the call here, and the unit goes to MLIR
    let compiled = frontend::compile_module(ctx, main).unwrap_or_else(|e| panic!("{e}"));
    let context = jit::context();
    let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
    jit::lower(&context, &mut module).unwrap();
    let orc = Arc::new(OrcJit::new().unwrap());
    let mut imports = Imports::new(Arc::new(Runtime::new()), 2);
    imports.add("lib", file);
    let imports = Arc::new(imports);
    imports.attach(&orc);
    orc.add_module(&module, 2).unwrap();
    let go: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("go").unwrap()) };
    // twice(5) = 7, then 7 + 7
    assert_eq!(go(5), 14);
    assert_eq!(go(0), 4);
    let mut loaded = imports.loaded();
    loaded.sort();
    assert_eq!(loaded, ["lib::inc", "lib::twice"]);
}

/// Two libraries that define a function of the same name sit side by side: every symbol of an item, the boxed entry of a function too, has the alias.
#[test]
fn two_libraries_with_the_same_function_name_do_not_collide() {
    use crate::dilm::Imports;
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::parser::ir::dilm::{Bodies, Roots};
    let make = |step: i64| {
        let ctx = Arc::new(DilContext::new());
        let lib = parse_module(
            &ctx,
            &format!("func.func @inc(%a: i64) -> i64 {{\n %k = arith.constant {step} : i64\n %r = arith.addi %a, %k : i64\n func.return %r : i64\n}}"),
            "lib.dil",
        )
        .unwrap();
        DilmFile::open(dilm::write(&jit::context(), &ctx, &lib).unwrap()).unwrap()
    };
    let (a, b) = (make(1), make(100));
    let ctx = Arc::new(DilContext::new());
    let mut main = parse_module(
        &ctx,
        "func.func @go(%n: i64) -> i64 {\n %x = func.call @a::@inc(%n) : (i64) -> i64\n %y = func.call @b::@inc(%x) : (i64) -> i64\n func.return %y : i64\n}",
        "main.dil",
    )
    .unwrap();
    main.link_dilm_with(&ctx, &a, "a", Roots::Referenced, Bodies::GenericsOnly).unwrap();
    main.link_dilm_with(&ctx, &b, "b", Roots::Referenced, Bodies::GenericsOnly).unwrap();
    let compiled = frontend::compile_module(ctx, main).unwrap_or_else(|e| panic!("{e}"));
    let context = jit::context();
    let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
    jit::lower(&context, &mut module).unwrap();
    let orc = Arc::new(OrcJit::new().unwrap());
    let mut imports = Imports::new(Arc::new(Runtime::new()), 2);
    imports.add("a", a);
    imports.add("b", b);
    let imports = Arc::new(imports);
    imports.attach(&orc);
    orc.add_module(&module, 2).unwrap();
    let go: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("go").unwrap()) };
    assert_eq!(go(5), 106);
}

const VTABLE: &str = "func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}\n\
    func.func @dbl(%a: i64) -> i64 {\n %r = arith.addi %a, %a : i64\n func.return %r : i64\n}\n\
    llvm.mlir.global constant @vt() {relocs = [{offset = 0 : i64, symbol = @inc}, {offset = 8 : i64, symbol = @dbl}]} : !llvm.array<2 x !llvm.ptr>\n\
    func.func @dispatch(%i: i64, %x: i64) -> i64 {\n %t = llvm.mlir.addressof @vt : !llvm.ptr\n %slot = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr\n \
    %raw = llvm.load %slot : !llvm.ptr -> !llvm.ptr\n %f = builtin.unrealized_conversion_cast %raw : !llvm.ptr to (i64) -> i64\n %r = func.call_indirect %f(%x) : (i64) -> i64\n func.return %r : i64\n}";

/// A table of function pointers as static data, run by the JIT alone (no VM wrote the addresses): `relocate` does.
#[test]
fn a_table_of_function_pointers_runs_on_the_jit_alone() {
    use dark_lang_common::runtime::Runtime;
    let compiled = frontend::compile(VTABLE).unwrap_or_else(|e| panic!("{e}"));
    let context = jit::context();
    let runtime = Runtime::new();
    let mut module = crate::build::build_with(&context, &compiled, Some(&runtime)).unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
    jit::lower(&context, &mut module).unwrap();
    let orc = OrcJit::new().unwrap();
    orc.add_module(&module, 2).unwrap();
    orc.publish(&runtime).unwrap();
    // before the addresses are written the table is zeros; after, it holds the functions
    let statics = crate::build::static_data(&context, &compiled).unwrap();
    assert_eq!(statics.len(), 1);
    assert_eq!(statics[0].relocs.iter().map(|(o, s, _)| (*o, s.as_str())).collect::<Vec<_>>(), [(0, "inc"), (8, "dbl")]);
    orc.relocate(&runtime, &statics).unwrap();
    let dispatch: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("dispatch").unwrap()) };
    assert_eq!((dispatch(0, 10), dispatch(1, 10)), (11, 20));
}

/// The table is an item of an MLIR file: it is read with the functions it names, and the addresses are written when they are in the JIT.
#[test]
fn a_table_of_function_pointers_in_an_mlir_file_is_linked_with_the_functions_it_names() {
    use crate::dilm::Imports;
    use dark_lang_common::runtime::Runtime;
    let ctx = Arc::new(DilContext::new());
    let lib = parse_module(&ctx, VTABLE, "lib.dil").unwrap();
    let file = DilmFile::open(dilm::write(&jit::context(), &ctx, &lib).unwrap_or_else(|e| panic!("{e}"))).unwrap();
    assert_eq!(file.item("vt").unwrap().deps, ["inc", "dbl"]);

    let context = jit::context();
    let compiled = frontend::compile(
        "module @lib {\n func.func private @dispatch(i64, i64) -> i64\n}\n\
         func.func @go(%i: i64, %x: i64) -> i64 {\n %r = func.call @lib::@dispatch(%i, %x) : (i64, i64) -> i64\n func.return %r : i64\n}",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let mut main = crate::build::build(&context, &compiled).unwrap();
    jit::lower(&context, &mut main).unwrap();
    let orc = Arc::new(OrcJit::new().unwrap());
    let mut imports = Imports::new(Arc::new(Runtime::new()), 2);
    imports.add("lib", file);
    let imports = Arc::new(imports);
    imports.attach(&orc);
    orc.add_module(&main, 2).unwrap();
    let go: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("go").unwrap()) };
    assert_eq!((go(0, 10), go(1, 10)), (11, 20));
    let mut loaded = imports.loaded();
    loaded.sort();
    assert_eq!(loaded, ["lib::dbl", "lib::dispatch", "lib::inc", "lib::vt"]);
}

/// Two functions that the JIT makes by themselves and that both call a third get private copies of it: each module names its copies apart, so the JIT's one
/// namespace does not see two definitions of the same name.
#[test]
fn functions_compiled_separately_that_share_a_callee_do_not_collide() {
    use dark_lang_dil::vm::Value;
    let source = "func.func @helper(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}\n\
        func.func @plain(%x: i64) -> i64 {\n %r = func.call @helper(%x) : (i64) -> i64\n func.return %r : i64\n}\n\
        func.func @one(%x: i64) -> i64 {\n %r = func.call @plain(%x) : (i64) -> i64\n func.return %r : i64\n}\n\
        func.func @two(%x: i64) -> i64 {\n %r = func.call @plain(%x) : (i64) -> i64\n func.return %r : i64\n}\n\
        func.func @main(%x: i64) -> i64 {\n %a = func.call @one(%x) : (i64) -> i64\n %b = func.call @two(%a) : (i64) -> i64\n func.return %b : i64\n}";
    let report = crate::diff::compare(source, "main", &[Value::Int(5)], 2).unwrap_or_else(|e| panic!("{e}"));
    assert!(report.divergence.is_none(), "the VM and the JIT diverge");
    assert_eq!(report.jit.result, Ok(Value::Int(7)));
}

/// The example of virtual dispatch (`examples/dil/vtable.dil`): the VM and the JIT compute the same, through the tables.
#[test]
fn the_vtable_example_runs_in_the_vm_and_in_the_jit() {
    use dark_lang_dil::vm::{Value, Vm};
    let source = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/dil/vtable.dil")).unwrap();
    let args = [Value::Int(3), Value::Int(4)];
    let vm = Vm::new();
    vm.add_source(&source).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(vm.call("main", &args), Ok(Value::Int(55)));
    let report = crate::diff::compare(&source, "main", &args, 2).unwrap_or_else(|e| panic!("{e}"));
    assert!(report.divergence.is_none(), "the VM and the JIT diverge");
    assert_eq!(report.jit.result, Ok(Value::Int(55)));
    // and for other sizes: 3x3 + 3x4 + ... is `w*w + w*h + w*h/2 + 2*(w+h) + 2*(w+h)`
    for (w, h) in [(1, 1), (2, 6), (7, 3)] {
        let expected = w * w + w * h + w * h / 2 + 4 * (w + h);
        let report = crate::diff::compare(&source, "main", &[Value::Int(w), Value::Int(h)], 2).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(report.jit.result, Ok(Value::Int(expected)), "{w}x{h}");
        assert!(report.divergence.is_none());
    }
}

/// A function passed as an argument (a value of a function type as a parameter): the JIT's entry for the function takes it as an address and gives MLIR the
/// function value it asked for.
#[test]
fn a_function_value_is_a_parameter_and_a_result_in_the_jit() {
    use dark_lang_dil::vm::Value;
    let source = "func.func @helper(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}\n\
        func.func @pick() -> ((i64) -> i64) {\n %f = func.constant @helper : (i64) -> i64\n func.return %f : (i64) -> i64\n}\n\
        func.func @call_via(%f: (i64) -> i64, %x: i64) -> i64 {\n %r = func.call_indirect %f(%x) : (i64) -> i64\n func.return %r : i64\n}\n\
        func.func @one(%x: i64) -> i64 {\n %f = func.call @pick() : () -> ((i64) -> i64)\n %r = func.call @call_via(%f, %x) : ((i64) -> i64, i64) -> i64\n func.return %r : i64\n}\n\
        func.func @main(%x: i64) -> i64 {\n %f = func.constant @helper : (i64) -> i64\n %a = func.call @call_via(%f, %x) : ((i64) -> i64, i64) -> i64\n %b = func.call @one(%a) : (i64) -> i64\n func.return %b : i64\n}";
    let report = crate::diff::compare(source, "main", &[Value::Int(5)], 2).unwrap_or_else(|e| panic!("{e}"));
    assert!(report.divergence.is_none(), "the VM and the JIT diverge");
    assert_eq!(report.jit.result, Ok(Value::Int(7)));
}

/// A function with several results, called from the VM and from the JIT: the answers are the same (the VM once gave the first result and zeros for the rest).
#[test]
fn a_function_with_several_results_agrees_in_the_vm_and_the_jit() {
    use dark_lang_dil::vm::Value;
    let source = "func.func @pair(%a: i64, %b: i64) -> (i64, i64) {\n %s = arith.addi %a, %b : i64\n %d = arith.subi %a, %b : i64\n func.return %s, %d : i64, i64\n}\n\
        func.func @main(%a: i64, %b: i64) -> i64 {\n %s, %d = func.call @pair(%a, %b) : (i64, i64) -> (i64, i64)\n %r = arith.muli %s, %d : i64\n func.return %r : i64\n}";
    let report = crate::diff::compare(source, "main", &[Value::Int(7), Value::Int(3)], 2).unwrap_or_else(|e| panic!("{e}"));
    assert!(report.divergence.is_none(), "the VM and the JIT diverge");
    assert_eq!((report.vm.result.clone(), report.jit.result.clone()), (Ok(Value::Int(40)), Ok(Value::Int(40))));
}

/// What LLVM makes of a function: the text of it in the optimized module.
fn optimized_function(text: &str, name: &str) -> String {
    let start = text.find(&format!("@{name}(")).unwrap_or_else(|| panic!("no `{name}` in:\n{text}"));
    let start = text[..start].rfind("define").expect("a define");
    let end = start + text[start..].find("\n}").expect("an end");
    text[start..end].to_owned()
}

/// A constant table is told to LLVM, which reads it: a call through an entry at a known index is a call of the function (and is inlined), and a load from a table of
/// numbers is the number. The addresses are still the runtime's: one copy, so the VM and the JIT agree on what the table is.
#[test]
fn llvm_reads_a_constant_table_and_calls_the_function_it_names_directly() {
    let source = format!(
        "{VTABLE}\n\
         llvm.mlir.global constant @numbers(dense<[10, 20, 30, 40]> : tensor<4xi64>) : !llvm.array<4 x i64>\n\
         func.func @known(%x: i64) -> i64 {{\n %t = llvm.mlir.addressof @vt : !llvm.ptr\n %one = arith.constant 1 : i64\n %slot = llvm.getelementptr %t[%one] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr\n \
         %raw = llvm.load %slot : !llvm.ptr -> !llvm.ptr\n %f = builtin.unrealized_conversion_cast %raw : !llvm.ptr to (i64) -> i64\n %r = func.call_indirect %f(%x) : (i64) -> i64\n func.return %r : i64\n}}\n\
         func.func @third() -> i64 {{\n %t = llvm.mlir.addressof @numbers : !llvm.ptr\n %two = arith.constant 2 : i64\n %at = llvm.getelementptr %t[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i64\n \
         %v = llvm.load %at : !llvm.ptr -> i64\n func.return %v : i64\n}}\n\
         func.func @pick(%i: i64) -> i64 {{\n %t = llvm.mlir.addressof @numbers : !llvm.ptr\n %at = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64\n \
         %v = llvm.load %at : !llvm.ptr -> i64\n func.return %v : i64\n}}"
    );
    let compiled = frontend::compile(&source).unwrap_or_else(|e| panic!("{e}"));
    let context = jit::context();
    let runtime = dark_lang_common::runtime::Runtime::new();
    let mut module = crate::build::build_with(&context, &compiled, Some(&runtime)).unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
    jit::lower(&context, &mut module).unwrap();
    let orc = OrcJit::new().unwrap();
    let text = orc.native_text(&module, 2).unwrap_or_else(|e| panic!("{e}")).optimized;
    // the known entry is `dbl`: no call through a pointer is left, and no load of the table
    let known = optimized_function(&text, "known");
    assert!(!known.contains("call") && !known.contains("@vt"), "{known}");
    // the number at a known index is a constant of the function
    let third = optimized_function(&text, "third");
    assert!(third.contains("ret i64 30"), "{third}");
    // and an index that is not known is a load, from the table
    let pick = optimized_function(&text, "pick");
    assert!(pick.contains("load") && pick.contains("@numbers"), "{pick}");
    // the table is not defined by the module (the runtime's copy is the one): it is only read
    assert!(!text.contains("@vt = constant") && !text.contains("@vt = internal"), "{text}");

    // it still runs, and gives what the table says
    orc.add_module(&module, 2).unwrap();
    orc.publish(&runtime).unwrap();
    orc.relocate(&runtime, &crate::build::static_data(&context, &compiled).unwrap()).unwrap();
    let call = |name: &str, x: i64| -> i64 {
        let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup(name).unwrap()) };
        f(x)
    };
    assert_eq!(call("known", 21), 42);
    assert_eq!((call("pick", 0), call("pick", 3)), (10, 40));
    let third: extern "C" fn() -> i64 = unsafe { std::mem::transmute(orc.lookup("third").unwrap()) };
    assert_eq!(third(), 30);
}

/// The dispatch loop of `examples/dil/jump_table.dil`: the program and the table are constants, so LLVM unrolls the loop, reads each opcode and the function it picks, and the
/// calls through the table are gone.
#[test]
fn the_jump_table_example_is_a_direct_computation_to_llvm() {
    use dark_lang_dil::vm::{Value, Vm};
    let source = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/dil/jump_table.dil")).unwrap();
    let compiled = frontend::compile(&source).unwrap_or_else(|e| panic!("{e}"));
    let context = jit::context();
    let runtime = dark_lang_common::runtime::Runtime::new();
    let mut module = crate::build::build_with(&context, &compiled, Some(&runtime)).unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
    jit::lower(&context, &mut module).unwrap();
    let orc = OrcJit::new().unwrap();
    let text = orc.native_text(&module, 2).unwrap_or_else(|e| panic!("{e}")).optimized;
    let run = optimized_function(&text, "run");
    assert!(!run.contains("call"), "{run}");

    // and the answers are the VM's, for several inputs
    let vm = Vm::new();
    vm.add_source(&source).unwrap();
    orc.add_module(&module, 2).unwrap();
    orc.publish(&runtime).unwrap();
    orc.relocate(&runtime, &crate::build::static_data(&context, &compiled).unwrap()).unwrap();
    let native: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("run").unwrap()) };
    for x in [-5, 0, 3, 7, 100] {
        let expected = {
            let mut a = x;
            for op in [0, 1, 3, 2, 0, 1] {
                a = match op {
                    0 => a + 1,
                    1 => a + a,
                    2 => -a,
                    _ => a * a,
                };
            }
            a
        };
        assert_eq!(native(x), expected, "native {x}");
        assert_eq!(vm.call("run", &[Value::Int(x)]), Ok(Value::Int(expected)), "VM {x}");
    }
}

/// What `llvm_reads_a_constant_table…` needs of a program: its optimized LLVM text and the JIT that holds it.
fn optimized_program(source: &str) -> (String, OrcJit, dark_lang_common::runtime::Runtime, Vec<dark_lang_dil::parser::ir::mlir::MlirData>) {
    let compiled = frontend::compile(source).unwrap_or_else(|e| panic!("{e}"));
    let context = jit::context();
    let runtime = dark_lang_common::runtime::Runtime::new();
    let mut module = crate::build::build_with(&context, &compiled, Some(&runtime)).unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
    jit::lower(&context, &mut module).unwrap();
    let orc = OrcJit::new().unwrap();
    let text = orc.native_text(&module, 2).unwrap_or_else(|e| panic!("{e}")).optimized;
    orc.add_module(&module, 2).unwrap();
    orc.publish(&runtime).unwrap();
    let statics = crate::build::static_data(&context, &compiled).unwrap();
    orc.relocate(&runtime, &statics).unwrap();
    (text, orc, runtime, statics)
}

/// A constant that mixes numbers and addresses (a struct: a tag and a method), an address some bytes into another symbol, and a big table of data: LLVM reads them all.
#[test]
fn llvm_reads_constants_that_mix_numbers_and_addresses_and_big_tables() {
    let big: Vec<String> = (0..32768u64).map(|i| (i * 7 % 1000).to_string()).collect();
    let source = format!(
        "func.func @inc(%a: i64) -> i64 {{\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}}\n\
         llvm.mlir.global constant @numbers(dense<[10, 20, 30, 40]> : tensor<4xi64>) : !llvm.array<4 x i64>\n\
         llvm.mlir.global constant @object(dense<[{}]> : tensor<8xi8>) {{relocs = [{{offset = 8 : i64, symbol = @inc}}, {{offset = 16 : i64, symbol = @numbers, addend = 16 : i64}}]}} : !llvm.struct<(i64, !llvm.ptr, !llvm.ptr)>\n\
         llvm.mlir.global constant @big(dense<[{}]> : tensor<32768xi64>) : !llvm.array<32768 x i64>\n\
         func.func @tag() -> i64 {{\n %t = llvm.mlir.addressof @object : !llvm.ptr\n %v = llvm.load %t : !llvm.ptr -> i64\n func.return %v : i64\n}}\n\
         func.func @method(%x: i64) -> i64 {{\n %t = llvm.mlir.addressof @object : !llvm.ptr\n %eight = arith.constant 8 : i64\n %slot = llvm.getelementptr %t[%eight] : (!llvm.ptr, i64) -> !llvm.ptr, i8\n \
         %raw = llvm.load %slot : !llvm.ptr -> !llvm.ptr\n %f = builtin.unrealized_conversion_cast %raw : !llvm.ptr to (i64) -> i64\n %r = func.call_indirect %f(%x) : (i64) -> i64\n func.return %r : i64\n}}\n\
         func.func @inner() -> i64 {{\n %t = llvm.mlir.addressof @object : !llvm.ptr\n %sixteen = arith.constant 16 : i64\n %slot = llvm.getelementptr %t[%sixteen] : (!llvm.ptr, i64) -> !llvm.ptr, i8\n \
         %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr\n %v = llvm.load %p : !llvm.ptr -> i64\n func.return %v : i64\n}}\n\
         func.func @far() -> i64 {{\n %t = llvm.mlir.addressof @big : !llvm.ptr\n %i = arith.constant 12345 : i64\n %at = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64\n %v = llvm.load %at : !llvm.ptr -> i64\n func.return %v : i64\n}}",
        // the tag 7, in the byte order of the target (the host's)
        7u64.to_ne_bytes().map(|b| b.to_string()).join(", "),
        big.join(", ")
    );
    let (text, orc, _runtime, _) = optimized_program(&source);
    let tag = optimized_function(&text, "tag");
    assert!(tag.contains("ret i64 7"), "{tag}");
    let method = optimized_function(&text, "method");
    assert!(!method.contains("call"), "{method}");
    // an address 16 bytes into `numbers` is `numbers[2]`
    let inner = optimized_function(&text, "inner");
    assert!(inner.contains("ret i64 30"), "{inner}");
    // a table of 32768 numbers is read too
    let expected = 12345u64 * 7 % 1000;
    let far = optimized_function(&text, "far");
    assert!(far.contains(&format!("ret i64 {expected}")), "{far}");

    let call = |name: &str| -> i64 {
        let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(orc.lookup(name).unwrap()) };
        f()
    };
    assert_eq!((call("tag"), call("inner"), call("far")), (7, 30, expected as i64));
    let method: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("method").unwrap()) };
    assert_eq!(method(41), 42);
}

fn bytes_text(bytes: &[u8]) -> String {
    format!("dense<[{}]> : tensor<{}xi8>", bytes.iter().map(u8::to_string).collect::<Vec<_>>().join(", "), bytes.len())
}

/// Constants that hold an address and also a field LLVM lays out in its own way: a struct laid out by the compiler (`reorder`), an `index`, a 128-bit integer, a half float, a pointer that
/// is a number, and a long array of numbers next to an address. Each is read by LLVM, and the offsets that it gives the fields are checked against ours before it is trusted.
#[test]
fn llvm_reads_constants_of_every_layout_that_hold_an_address() {
    let inc = "func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}\n";
    // reorder: the pointer first (8), then the bytes `a` and `b`
    let mut reordered = vec![0u8; 16];
    reordered[8] = 5;
    reordered[9] = 6;
    // index, i128, f16, pointer (an image is in the byte order of the target, the host's)
    // (an i128 is aligned to 16 bytes on x86-64 and aarch64 and to 8 on s390x: the fields after it move with it)
    let wide_at = if cfg!(target_arch = "s390x") { 8 } else { 16 };
    let (half_at, ptr_at) = (wide_at + 16, wide_at + 24);
    let mut mixed = vec![0u8; wide_at + 32];
    mixed[0..8].copy_from_slice(&3u64.to_ne_bytes());
    mixed[wide_at..wide_at + 16].copy_from_slice(&77u128.to_ne_bytes());
    mixed[half_at..half_at + 2].copy_from_slice(&0x4400u16.to_ne_bytes());
    mixed[ptr_at..ptr_at + 8].copy_from_slice(&0x1000u64.to_ne_bytes());
    // a pointer and twelve numbers
    let mut table = vec![0u8; 8];
    for i in 0..12u64 {
        table.extend_from_slice(&(i * i + 100).to_ne_bytes());
    }
    let load_byte = |name: &str, global: &str, at: i64, ty: &str, finish: &str| {
        format!(
            "func.func @{name}() -> i64 {{\n %t = llvm.mlir.addressof @{global} : !llvm.ptr\n %at = arith.constant {at} : i64\n %p = llvm.getelementptr %t[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8\n \
             %v = llvm.load %p : !llvm.ptr -> {ty}\n {finish}\n func.return %r : i64\n}}\n"
        )
    };
    let source = format!(
        "{inc}\
         llvm.mlir.global constant @reordered({}) {{relocs = [{{offset = 0 : i64, symbol = @inc}}]}} : !llvm.struct<(i8, !llvm.ptr, i8)>\n\
         llvm.mlir.global constant @mixed({}) {{relocs = [{{offset = {ptr_at} : i64, symbol = @inc}}]}} : !llvm.struct<(i64, i128, f16, !llvm.ptr)>\n\
         llvm.mlir.global constant @numbered({}) {{relocs = []}} : !llvm.struct<(i64, !llvm.ptr)>\n\
         llvm.mlir.global constant @run({}) {{relocs = [{{offset = 0 : i64, symbol = @inc}}]}} : !llvm.struct<(!llvm.ptr, !llvm.array<12 x i64>)>\n\
         llvm.mlir.global constant @reord({}) {{relocs = [{{offset = 0 : i64, symbol = @inc}}]}} : struct<reorder, a: i8, p: !llvm.ptr, b: i8>\n\
         llvm.mlir.global constant @idx({}) {{relocs = [{{offset = 8 : i64, symbol = @inc}}]}} : struct<n: index, p: !llvm.ptr>\n\
         func.func @reord_call(%x: i64) -> i64 {{\n %t = llvm.mlir.addressof @reord : !llvm.ptr\n %raw = llvm.load %t : !llvm.ptr -> !llvm.ptr\n %f = builtin.unrealized_conversion_cast %raw : !llvm.ptr to (i64) -> i64\n \
         %r = func.call_indirect %f(%x) : (i64) -> i64\n func.return %r : i64\n}}\n\
         func.func @idx_call(%x: i64) -> i64 {{\n %t = llvm.mlir.addressof @idx : !llvm.ptr\n %eight = arith.constant 8 : i64\n %slot = llvm.getelementptr %t[%eight] : (!llvm.ptr, i64) -> !llvm.ptr, i8\n %raw = llvm.load %slot : !llvm.ptr -> !llvm.ptr\n \
         %f = builtin.unrealized_conversion_cast %raw : !llvm.ptr to (i64) -> i64\n %r = func.call_indirect %f(%x) : (i64) -> i64\n func.return %r : i64\n}}\n\
         {}{}{}{}{}{}{}",
        bytes_text(&reordered),
        bytes_text(&mixed),
        bytes_text(&{
            let mut b = vec![0u8; 16];
            b[8..].copy_from_slice(&0x1000u64.to_ne_bytes());
            b
        }),
        bytes_text(&table),
        bytes_text(&reordered),
        bytes_text(&{
            let mut b = vec![0u8; 16];
            b[0..8].copy_from_slice(&9u64.to_ne_bytes());
            b
        }),
        load_byte("reord_a", "reord", 8, "i8", "%r = arith.extui %v : i8 to i64"),
        load_byte("reord_b", "reord", 9, "i8", "%r = arith.extui %v : i8 to i64"),
        load_byte("idx_n", "idx", 0, "i64", "%r = arith.addi %v, %v : i64"),
        load_byte("tagged", "mixed", 0, "i64", "%r = llvm.mlir.constant(0 : i64) : i64").replace("%r = llvm.mlir.constant(0 : i64) : i64", "%r = arith.addi %v, %v : i64"),
        load_byte("wide", "mixed", wide_at as i64, "i128", "%r = arith.trunci %v : i128 to i64"),
        load_byte("number", "numbered", 8, "!llvm.ptr", "%r = llvm.ptrtoint %v : !llvm.ptr to i64"),
        load_byte("run_at", "run", 8 + 8 * 7, "i64", "%r = arith.addi %v, %v : i64"),
    );
    // (the reordered struct has its own field order: `i8, ptr, i8` is laid out as the pointer, `a`, `b`; the half float is read as a double)
    let source = source.replace("!llvm.struct<(i8, !llvm.ptr, i8)>", "!llvm.struct<(i8, !llvm.ptr, i8)>");
    let compiled = frontend::compile(&source);
    let compiled = match compiled {
        Ok(c) => c,
        Err(e) => panic!("{e}"),
    };
    let context = jit::context();
    let runtime = dark_lang_common::runtime::Runtime::new();
    let mut module = crate::build::build_with(&context, &compiled, Some(&runtime)).unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
    jit::lower(&context, &mut module).unwrap();
    let orc = OrcJit::new().unwrap();
    let text = orc.native_text(&module, 2).unwrap_or_else(|e| panic!("{e}")).optimized;
    // (a call through the table of the reordered struct, and of the one with an `index`, is a call of `inc`)
    for name in ["reord_call", "idx_call"] {
        let f = optimized_function(&text, name);
        assert!(!f.contains(" call "), "{name}: {f}");
    }
    for (name, constant) in [("reord_a", "ret i64 5"), ("reord_b", "ret i64 6"), ("idx_n", "ret i64 18"), ("tagged", "ret i64 6"), ("wide", "ret i64 77"), ("number", "ret i64 4096"), ("run_at", &format!("ret i64 {}", 2 * (7 * 7 + 100)))] {
        let f = optimized_function(&text, name);
        assert!(f.contains(constant), "{name}: {f}");
    }
}

// MARK: generic functions as MLIR

const GENERIC_LIB: &str = "!I = !gen.t<0: integer>\n\
    func.func @add(%a: !I, %b: !I) -> !I {\n %s = gen.add %a, %b : !I\n func.return %s : !I\n}\n\
    func.func @twice_g(%a: !I) -> !I {\n %r = func.call @add(%a, %a) : (!I, !I) -> !I\n func.return %r : !I\n}\n\
    func.func @inc_one(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = func.call @add(%a, %one) : (i64, i64) -> i64\n func.return %r : i64\n}\n\
    !S = struct<a: !I>\n\
    func.func @boxed(%m: memref<1x!S>) -> !I {\n %z = arith.constant 0 : index\n %s = memref.load %m[%z] : memref<1x!S>\n \
    %a = struct.extract %s, a : !S\n func.return %a : !I\n}";

fn generic_file() -> DilmFile {
    let ctx = Arc::new(DilContext::new());
    let lib = parse_module(&ctx, GENERIC_LIB, "lib.dil").unwrap();
    DilmFile::open(dilm::write(&jit::context(), &ctx, &lib).unwrap_or_else(|e| panic!("{e}"))).unwrap()
}

/// A generic function MLIR can hold is written as MLIR too (its `gen` artifact), next to its IR; one it cannot hold (a memref of a struct with a parameter in it: MLIR's memref takes no `gen` struct as its element) is IR only.
#[test]
fn a_generic_function_is_kept_as_ir_and_as_generic_mlir() {
    use dark_lang_dil::parser::ir::dilm::GEN_ARTIFACT;
    let file = generic_file();
    let item = |name: &str| file.item(name).unwrap();
    for name in ["add", "twice_g", "boxed"] {
        assert_eq!(item(name).payload, Payload::Ir, "{name} keeps its IR, for the VM");
    }
    for name in ["add", "twice_g"] {
        let stored = file.artifact(item(name), GEN_ARTIFACT, "").unwrap_or_else(|| panic!("{name} has its MLIR form"));
        assert!(stored.starts_with(b"ML\xefR"), "{name}: MLIR bytecode");
    }
    assert!(file.artifact(item("boxed"), GEN_ARTIFACT, "").is_none(), "a memref of a generic struct has no MLIR form");
    // the concrete function that calls a generic one is MLIR as before
    assert_eq!(item("inc_one").payload, Payload::Mlir);
}

/// A program that imports with `Bodies::None` gets the generic functions as declarations, no IR body; its MLIR module takes the stored bodies, MLIR makes
/// the instances, and the concrete item that calls a generic function of its file gets that function's body when it is loaded.
#[test]
fn a_program_specializes_the_stored_mlir_of_an_imported_generic_function() {
    use crate::dilm::Imports;
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::parser::ir::dilm::{Bodies, Roots};
    let file = generic_file();
    let ctx = Arc::new(DilContext::new());
    let mut main = parse_module(
        &ctx,
        "func.func @go(%n: i64) -> i64 {\n %a = func.call @lib::@twice_g(%n) : (i64) -> i64\n %b = func.call @lib::@inc_one(%a) : (i64) -> i64\n \
         %c = func.call @lib::@add(%b, %b) : (i64, i64) -> i64\n func.return %c : i64\n}",
        "main.dil",
    )
    .unwrap();
    let report = main.link_dilm_with(&ctx, &file, "lib", Roots::Referenced, Bodies::None).unwrap_or_else(|e| panic!("{e}"));
    let mut declared = report.declarations.clone();
    declared.sort();
    // the generic functions too: the file has them as MLIR
    assert_eq!(declared, ["add", "inc_one", "twice_g"]);
    let compiled = frontend::compile_module(ctx, main).unwrap_or_else(|e| panic!("{e}"));
    let context = jit::context();
    let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
    let mut imports = Imports::new(Arc::new(Runtime::new()), 2);
    imports.add("lib", file);
    let imports = Arc::new(imports);
    let mut linked = imports.link_generics(&context, &mut module).unwrap_or_else(|e| panic!("{e}"));
    linked.sort();
    assert_eq!(linked, ["lib::add", "lib::twice_g"]);
    assert!(melior::ir::operation::OperationLike::verify(&module.as_operation()), "{}", module.as_operation());
    jit::lower(&context, &mut module).unwrap_or_else(|e| panic!("{e}"));
    let orc = Arc::new(OrcJit::new().unwrap());
    imports.attach(&orc);
    orc.add_module(&module, 2).unwrap();
    let go: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(orc.lookup("go").unwrap()) };
    // a = 2n, b = 2n + 1, c = 2b
    for n in [0i64, 5, -7] {
        assert_eq!(go(n), 4 * n + 2, "go({n})");
    }
    assert_eq!(imports.loaded(), ["lib::inc_one"]);
}

#[test]
fn dyn_dialect_compacts_vtables_and_runs_natively_on_jit() {
    use dark_lang_common::runtime::Runtime;
    let bytes = |words: &[u64]| -> String {
        let b: Vec<String> = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .map(|x| (x as i8).to_string())
            .collect();
        format!("dense<[{}]> : tensor<{}xi8>", b.join(", "), b.len())
    };
    let vt_a = bytes(&[8, 8, 0, 0]);
    let vt_b = bytes(&[16, 8, 0, 0]);
    let src = format!(
        "func.func private @add1(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
           %c = arith.constant 1 : i64\n\
           %r = arith.addi %x, %c : i64\n\
           func.return %r : i64\n\
         }}\n\
         func.func private @unused_a(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
           func.return %x : i64\n\
         }}\n\
         func.func private @mul3(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
           %c = arith.constant 3 : i64\n\
           %r = arith.muli %x, %c : i64\n\
           func.return %r : i64\n\
         }}\n\
         func.func private @unused_b(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
           func.return %x : i64\n\
         }}\n\
         llvm.mlir.global private constant @vt_a({vt_a}) {{relocs = [{{offset = 16 : i64, symbol = @add1, addend = 0 : i64}}, {{offset = 24 : i64, symbol = @unused_a, addend = 0 : i64}}], vtable_trait = \"Op\"}} : array<32xi8>\n\
         llvm.mlir.global private constant @vt_b({vt_b}) {{relocs = [{{offset = 16 : i64, symbol = @mul3, addend = 0 : i64}}, {{offset = 24 : i64, symbol = @unused_b, addend = 0 : i64}}], vtable_trait = \"Op\"}} : array<32xi8>\n\
         func.func @dispatch(%pick: i64, %x: i64) -> i64 {{\n\
           %z = llvm.mlir.zero : !llvm.ptr\n\
           %c0 = arith.constant 0 : i64\n\
           %is_a = arith.cmpi ne, %pick, %c0 : i64\n\
           %a = llvm.mlir.addressof @vt_a : !llvm.ptr\n\
           %b = llvm.mlir.addressof @vt_b : !llvm.ptr\n\
           %vt = arith.select %is_a, %a, %b : !llvm.ptr\n\
           %r = dyn.call %z, %vt, \"Op\"[2](%x) : (i64) -> i64\n\
           func.return %r : i64\n\
         }}"
    );
    let compiled = frontend::compile(&src).unwrap_or_else(|e| panic!("{e}"));
    let ir = compiled.text();
    // `FOR_MLIR` ran `compact-vtables` + `symbol-dce`: both vtables shrunk to 8 bytes (1 slot)
    // and unused private methods were eliminated before MLIR!
    assert!(ir.contains("array<8xi8>"), "{ir}");
    assert!(!ir.contains("@unused_a") && !ir.contains("@unused_b"), "{ir}");

    let context = jit::context();
    let runtime = Runtime::new();
    let mut module = crate::build::build_with(&context, &compiled, Some(&runtime))
        .unwrap_or_else(|e| panic!("{e}:\n{ir}"));
    jit::lower(&context, &mut module).unwrap_or_else(|e| panic!("{e}"));
    let orc = OrcJit::new().unwrap();
    orc.add_module(&module, 2).unwrap();
    orc.publish(&runtime).unwrap();
    let statics = crate::build::static_data(&context, &compiled).unwrap();
    assert_eq!(statics.len(), 2);
    assert!(statics.iter().all(|s| s.bytes.len() == 8 && s.relocs.len() == 1));
    orc.relocate(&runtime, &statics).unwrap();
    let dispatch: extern "C" fn(i64, i64) -> i64 =
        unsafe { std::mem::transmute(orc.lookup("dispatch").unwrap()) };
    assert_eq!(dispatch(1, 10), 11);
    assert_eq!(dispatch(0, 10), 30);
}

#[test]
fn dyn_dialect_single_implementor_devirtualizes_and_runs_natively_on_jit() {
    use dark_lang_common::runtime::Runtime;
    let bytes = |words: &[u64]| -> String {
        let b: Vec<String> = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .map(|x| (x as i8).to_string())
            .collect();
        format!("dense<[{}]> : tensor<{}xi8>", b.join(", "), b.len())
    };
    let vt = bytes(&[24, 8, 0]);
    let src = format!(
        "func.func private @calc(%d: !llvm.ptr, %x: i64) -> i64 {{\n\
           %c = arith.constant 5 : i64\n\
           %r = arith.addi %x, %c : i64\n\
           func.return %r : i64\n\
         }}\n\
         llvm.mlir.global private constant @vt_only({vt}) {{relocs = [{{offset = 16 : i64, symbol = @calc, addend = 0 : i64}}], vtable_trait = \"Single\"}} : array<24xi8>\n\
         func.func @helper(%d: !llvm.ptr, %vt: !llvm.ptr, %x: i64) -> i64 {{\n\
           %sz = dyn.slot_word %vt, \"Single\"[0] : index\n\
           %szi = arith.index_cast %sz : index to i64\n\
           %r = dyn.call %d, %vt, \"Single\"[2](%x) : (i64) -> i64\n\
           %sum = arith.addi %r, %szi : i64\n\
           func.return %sum : i64\n\
         }}\n\
         func.func @main(%x: i64) -> i64 {{\n\
           %z = llvm.mlir.zero : !llvm.ptr\n\
           %vt = llvm.mlir.addressof @vt_only : !llvm.ptr\n\
           %r = func.call @helper(%z, %vt, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64\n\
           func.return %r : i64\n\
         }}"
    );
    let compiled = frontend::compile(&src).unwrap_or_else(|e| panic!("{e}"));
    let ir = compiled.text();
    assert!(!ir.contains("dyn.call"), "{ir}");
    assert!(!ir.contains("dyn.slot_word"), "{ir}");

    let context = jit::context();
    let runtime = Runtime::new();
    let mut module = crate::build::build_with(&context, &compiled, Some(&runtime))
        .unwrap_or_else(|e| panic!("{e}:\n{ir}"));
    jit::lower(&context, &mut module).unwrap_or_else(|e| panic!("{e}"));
    let orc = OrcJit::new().unwrap();
    orc.add_module(&module, 2).unwrap();
    orc.publish(&runtime).unwrap();
    let main: extern "C" fn(i64) -> i64 =
        unsafe { std::mem::transmute(orc.lookup("main").unwrap()) };
    assert_eq!(main(10), 39);
}

#[test]
fn the_dyn_example_runs_in_the_vm_and_in_the_jit() {
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/dil/dyn.dil");
    let src = std::fs::read_to_string(&path).expect("examples/dil/dyn.dil");

    // 1. VM execution
    let vm = Vm::new();
    vm.add_source(&src).unwrap();
    assert_eq!(vm.call("main", &[Value::Int(3), Value::Int(4)]).unwrap(), Value::Int(60));

    // 2. JIT execution (compacts `Shape` vtables 32B -> 16B, devirtualizes `Bias` completely)
    let compiled = frontend::compile(&src).unwrap_or_else(|e| panic!("{e}"));
    let ir = compiled.text();
    assert!(ir.contains("array<16xi8>"), "Shape vtables compacted to 16 bytes:\n{ir}");
    assert!(!ir.contains("@square_perimeter") && !ir.contains("@rect_perimeter"), "{ir}");
    assert!(
        !ir.contains("dyn.call %data, %vt, \"Bias\"")
            && !ir.contains("dyn.slot_word %vt, \"Bias\"")
            && ir.contains("func.call @add_bias"),
        "Bias fully devirtualized:\n{ir}"
    );

    let context = jit::context();
    let runtime = Runtime::new();
    let mut module = crate::build::build_with(&context, &compiled, Some(&runtime))
        .unwrap_or_else(|e| panic!("{e}:\n{ir}"));
    jit::lower(&context, &mut module).unwrap_or_else(|e| panic!("{e}"));
    let orc = OrcJit::new().unwrap();
    orc.add_module(&module, 2).unwrap();
    orc.publish(&runtime).unwrap();
    let statics = crate::build::static_data(&context, &compiled).unwrap();
    orc.relocate(&runtime, &statics).unwrap();
    let main: extern "C" fn(i64, i64) -> i64 =
        unsafe { std::mem::transmute(orc.lookup("main").unwrap()) };
    assert_eq!(main(3, 4), 60);
}

#[test]
fn phase2_dedup_dead_fields_speculate_and_licm_run_in_vm_and_jit() {
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        vm::{Value, Vm},
    };
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    // 1. `dedup-vtables` + `devirtualize` + `dead-fields` inside the default MLIR JIT pipeline (`FOR_MLIR`).
    let src = "\
func.func private @thunk_a(%d: !llvm.ptr, %x: i64) -> i64 {
  %c = arith.constant 7 : i64
  %r = arith.addi %x, %c : i64
  func.return %r : i64
}
func.func private @thunk_b(%self: !llvm.ptr, %val: i64) -> i64 {
  %k = arith.constant 7 : i64
  %res = arith.addi %val, %k : i64
  func.return %res : i64
}
llvm.mlir.global private constant @vt_a(
  dense<[8, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]> : tensor<24xi8>
) {
  relocs = [{offset = 16 : i64, symbol = @thunk_a, addend = 0 : i64}],
  vtable_trait = \"Dup\"
} : array<24xi8>
llvm.mlir.global private constant @vt_b(
  dense<[8, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]> : tensor<24xi8>
) {
  relocs = [{offset = 16 : i64, symbol = @thunk_b, addend = 0 : i64}],
  vtable_trait = \"Dup\"
} : array<24xi8>
func.func private @unwrap_x(%p: struct<reorder, live_x: i64, dead_y: i64>) -> i64 {
  %x = struct.extract %p, live_x : struct<reorder, live_x: i64, dead_y: i64>
  func.return %x : i64
}
func.func @main(%pick: i1, %a: i64, %b: i64) -> i64 {
  %s = struct.make %a, %b : struct<reorder, live_x: i64, dead_y: i64>
  %x = func.call @unwrap_x(%s) : (struct<reorder, live_x: i64, dead_y: i64>) -> i64
  %z = llvm.mlir.zero : !llvm.ptr
  %va = llvm.mlir.addressof @vt_a : !llvm.ptr
  %vb = llvm.mlir.addressof @vt_b : !llvm.ptr
  %vt = arith.select %pick, %va, %vb : !llvm.ptr
  %sz = dyn.slot_word %vt, \"Dup\"[0] : index
  %szi = arith.index_cast %sz : index to i64
  %r = dyn.call %z, %vt, \"Dup\"[2](%x) : (i64) -> i64
  %out = arith.addi %r, %szi : i64
  func.return %out : i64
}";

    let vm = Vm::new();
    vm.add_source(src).unwrap();
    assert_eq!(vm.call("main", &[Value::Int(1), Value::Int(10), Value::Int(99)]).unwrap(), Value::Int(25));
    assert_eq!(vm.call("main", &[Value::Int(0), Value::Int(10), Value::Int(99)]).unwrap(), Value::Int(25));

    let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
    let ir = compiled.text();
    assert!(!ir.contains("dyn.call") && !ir.contains("dyn.slot_word"), "dedup enabled devirt:\n{ir}");
    assert!(!ir.contains("@thunk_b") && !ir.contains("@vt_b"), "dedup removed duplicate:\n{ir}");
    assert!(!ir.contains("dead_y"), "dead-fields shrunk reorder struct:\n{ir}");

    let context = jit::context();
    let runtime = Runtime::new();
    let mut module = crate::build::build_with(&context, &compiled, Some(&runtime))
        .unwrap_or_else(|e| panic!("{e}:\n{ir}"));
    jit::lower(&context, &mut module).unwrap_or_else(|e| panic!("{e}"));
    let orc = OrcJit::new().unwrap();
    orc.add_module(&module, 2).unwrap();
    orc.publish(&runtime).unwrap();
    let main_fn: extern "C" fn(bool, i64, i64) -> i64 =
        unsafe { std::mem::transmute(orc.lookup("main").unwrap()) };
    assert_eq!(main_fn(true, 10, 99), 25);
    assert_eq!(main_fn(false, 10, 99), 25);

    // 2. `speculate-devirt` + `inline` + `simplify-cfg` + `licm` on `examples/dil/dyn.dil` lowers & runs in ORC JIT!
    let dyn_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/dil/dyn.dil");
    let dyn_src = std::fs::read_to_string(&dyn_path).expect("examples/dil/dyn.dil");
    let mut dyn_compiled = frontend::compile(&dyn_src).unwrap_or_else(|e| panic!("{e}"));
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let spec_pipe = Pipeline::parse(
        "speculate-devirt, inline, simplify-cfg, simplify, symbol-dce, check-mlir",
        &registry,
    )
    .unwrap();
    let mut pm = PassManager::new();
    pm.set_pipeline(spec_pipe).keep_going(true);
    pm.run(&dyn_compiled.ctx, &mut dyn_compiled.module, &consumer, &codes)
        .unwrap_or_else(|_| panic!("{}", capture.take()));
    let spec_ir = dyn_compiled.text();
    assert!(!spec_ir.contains("dyn.call") && !spec_ir.contains("dyn.slot_word"), "{spec_ir}");

    let context2 = jit::context();
    let runtime2 = Runtime::new();
    let mut module2 = crate::build::build_with(&context2, &dyn_compiled, Some(&runtime2))
        .unwrap_or_else(|e| panic!("{e}:\n{spec_ir}"));
    jit::lower(&context2, &mut module2).unwrap_or_else(|e| panic!("{e}"));
    let orc2 = OrcJit::new().unwrap();
    orc2.add_module(&module2, 2).unwrap();
    orc2.publish(&runtime2).unwrap();
    let statics2 = crate::build::static_data(&context2, &dyn_compiled).unwrap();
    orc2.relocate(&runtime2, &statics2).unwrap();
    let main2: extern "C" fn(i64, i64) -> i64 =
        unsafe { std::mem::transmute(orc2.lookup("main").unwrap()) };
    assert_eq!(main2(3, 4), 60);
}

#[test]
fn hot_loop_virtual_inlining_and_empty_struct_elimination_run_in_vm_and_jit() {
    use dark_lang_common::runtime::Runtime;
    use dark_lang_dil::vm::{Value, Vm};

    let src = "\
func.func private @step_add(%d: !llvm.ptr, %acc: i64) -> i64 {
  %k = llvm.load %d : !llvm.ptr -> i64
  %r = arith.addi %acc, %k : i64
  func.return %r : i64
}
func.func private @step_mul(%d: !llvm.ptr, %acc: i64) -> i64 {
  %k = llvm.load %d : !llvm.ptr -> i64
  %two = arith.constant 2 : i64
  %k2 = arith.muli %k, %two : i64
  %r = arith.addi %acc, %k2 : i64
  func.return %r : i64
}
llvm.mlir.global private constant @vt_add(
  dense<[8, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]> : tensor<24xi8>
) {
  relocs = [{offset = 16 : i64, symbol = @step_add, addend = 0 : i64}],
  vtable_trait = \"HotStep\"
} : array<24xi8>
llvm.mlir.global private constant @vt_mul(
  dense<[8, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]> : tensor<24xi8>
) {
  relocs = [{offset = 16 : i64, symbol = @step_mul, addend = 0 : i64}],
  vtable_trait = \"HotStep\"
} : array<24xi8>
func.func private @tagged_loop(%tag: struct<>, %d: !llvm.ptr, %vt: !llvm.ptr, %n: index) -> (struct<>, i64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i64
  %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i64) {
    %next = dyn.call %d, %vt, \"HotStep\"[2](%acc) : (i64) -> i64
    scf.yield %next : i64
  }
  func.return %tag, %sum : struct<>, i64
}
func.func @main(%pick: i1, %k: i64, %n: index) -> i64 {
  %one = arith.constant 1 : i64
  %slot = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  llvm.store %k, %slot : i64, !llvm.ptr
  %va = llvm.mlir.addressof @vt_add : !llvm.ptr
  %vb = llvm.mlir.addressof @vt_mul : !llvm.ptr
  %vt = arith.select %pick, %va, %vb : !llvm.ptr
  %tag = struct.make : struct<>
  %out_tag, %r = func.call @tagged_loop(%tag, %slot, %vt, %n) : (struct<>, !llvm.ptr, !llvm.ptr, index) -> (struct<>, i64)
  func.return %r : i64
}";

    let vm = Vm::new();
    vm.add_source(src).unwrap();
    assert_eq!(vm.call("main", &[Value::Int(1), Value::Int(5), Value::Int(6)]).unwrap(), Value::Int(30));
    assert_eq!(vm.call("main", &[Value::Int(0), Value::Int(5), Value::Int(6)]).unwrap(), Value::Int(60));

    let compiled = frontend::compile(src).unwrap_or_else(|e| panic!("{e}"));
    let ir = compiled.text();
    // `FOR_MLIR` runs `speculate-devirt-loops` (versions the loop to direct `func.call`) AND
    // `elim-empty-structs` (removes all `struct<>` params/results/makes completely)!
    assert!(!ir.contains("dyn.call"), "hot loop versioned away dyn.call:\n{ir}");
    assert!(!ir.contains("struct<>") && !ir.contains("struct.make"), "empty struct eliminated:\n{ir}");

    let context = jit::context();
    let runtime = Runtime::new();
    let mut module = crate::build::build_with(&context, &compiled, Some(&runtime))
        .unwrap_or_else(|e| panic!("{e}:\n{ir}"));
    jit::lower(&context, &mut module).unwrap_or_else(|e| panic!("{e}"));
    let orc = OrcJit::new().unwrap();
    // Verify LLVM -O2 natively inlines the versioned direct calls inside the hot loops!
    let opt_llvm = orc.native_text(&module, 2).unwrap_or_else(|e| panic!("{e}")).optimized;
    let main_llvm = optimized_function(&opt_llvm, "main");
    assert!(!main_llvm.contains("call "), "LLVM -O2 inlined versioned virtual loop:\n{main_llvm}");

    orc.add_module(&module, 2).unwrap();
    orc.publish(&runtime).unwrap();
    let statics = crate::build::static_data(&context, &compiled).unwrap();
    orc.relocate(&runtime, &statics).unwrap();
    let main_fn: extern "C" fn(bool, i64, usize) -> i64 =
        unsafe { std::mem::transmute(orc.lookup("main").unwrap()) };
    assert_eq!(main_fn(true, 5, 6), 30, "IR:\n{ir}\nLLVM:\n{main_llvm}");
    assert_eq!(main_fn(false, 5, 6), 60, "IR:\n{ir}\nLLVM:\n{main_llvm}");
}
