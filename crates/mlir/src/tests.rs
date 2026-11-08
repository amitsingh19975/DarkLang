use std::sync::Arc;

use crate::{frontend, jit, orc::OrcJit};

/// Source to a JIT holding it: compile, print, parse in MLIR, lower, translate, and add to ORC.
fn jitted(src: &str) -> OrcJit {
    let compiled = frontend::compile(src, None).unwrap_or_else(|e| panic!("{e}"));
    let context = jit::context();
    let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
    jit::lower(&context, &mut module).expect("lowers");
    let orc = OrcJit::new().expect("a JIT");
    orc.add_module(&module, 2).expect("adds");
    orc
}

fn function<F: Copy>(orc: &OrcJit, name: &str) -> F {
    assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<usize>());
    let address = orc.lookup(name).unwrap_or_else(|e| panic!("{e}"));
    unsafe { std::mem::transmute_copy(&address) }
}

#[test]
fn a_function_is_compiled_and_called() {
    let orc = jitted("func.func @add(%a: i64, %b: i64) -> i64 {\n %c = arith.addi %a, %b : i64\n func.return %c : i64\n}");
    let add: extern "C" fn(i64, i64) -> i64 = function(&orc, "add");
    assert_eq!(add(2, 40), 42);
}

#[test]
fn control_flow_with_block_arguments() {
    let orc = jitted(
        "func.func @sum(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n cf.br ^head(%zero, %zero : i64, i64)\n ^head(%i: i64, %acc: i64):\n %c = arith.cmpi slt, %i, %n : i64\n cf.cond_br %c, ^body, ^exit\n ^body:\n %acc2 = arith.addi %acc, %i : i64\n %i2 = arith.addi %i, %one : i64\n cf.br ^head(%i2, %acc2 : i64, i64)\n ^exit:\n func.return %acc : i64\n}",
    );
    let sum: extern "C" fn(i64) -> i64 = function(&orc, "sum");
    assert_eq!(sum(10), 45);
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use super::*;

    #[test]
    fn an_asm_block_runs() {
        let orc = jitted("func.func @asmadd(%a: i64, %b: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) {\n add x0, x0, x1\n }\n func.return %r : i64\n}");
        let f: extern "C" fn(i64, i64) -> i64 = function(&orc, "asmadd");
        assert_eq!(f(30, 12), 42);
    }

    #[test]
    fn virtual_registers_and_several_outputs() {
        // two outputs come back as a struct and are taken apart
        let orc = jitted("func.func @pair(%a: i64) -> (i64, i64) {\n %x, %y = asm.block aarch64 ins(gp64 $a = %a) outs(gp64 $x : i64, gp64 $y : i64) {\n add $x, $a, #1\n add $y, $a, #2\n }\n func.return %x, %y : i64, i64\n}");
        #[repr(C)]
        struct Pair(i64, i64);
        let f: extern "C" fn(i64) -> Pair = function(&orc, "pair");
        let Pair(x, y) = f(10);
        assert_eq!((x, y), (11, 12));
    }

    #[test]
    fn an_inferred_clobber_keeps_the_callers_registers_safe() {
        // the block uses x9 as scratch without declaring it: the inferred clobber makes LLVM keep nothing live there
        let orc = jitted("func.func @scratch(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) {\n mov x9, x0\n add x0, x9, x9\n }\n func.return %r : i64\n}");
        let f: extern "C" fn(i64) -> i64 = function(&orc, "scratch");
        assert_eq!(f(21), 42);
    }
}

#[test]
fn the_jit_is_shared_between_threads() {
    let orc = Arc::new(jitted("func.func @add(%a: i64, %b: i64) -> i64 {\n %c = arith.addi %a, %b : i64\n func.return %c : i64\n}"));
    let handles: Vec<_> = (0..4)
        .map(|i| {
            let orc = orc.clone();
            std::thread::spawn(move || {
                let add: extern "C" fn(i64, i64) -> i64 = function(&orc, "add");
                add(i, 100)
            })
        })
        .collect();
    let results: Vec<i64> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(results, [100, 101, 102, 103]);
}

mod dialects {
    use super::*;

    #[test]
    fn structs_by_value_are_made_changed_taken_apart_and_passed() {
        let orc = jitted(
            "func.func @first(%s: struct<x: i64, y: i64>) -> i64 {\n %x = struct.extract %s, x : struct<x: i64, y: i64>\n func.return %x : i64\n}\n\
             func.func @f(%a: i64, %b: i64) -> i64 {\n %s = struct.make %a, %b : struct<x: i64, y: i64>\n %t = struct.insert %b into %s, x : struct<x: i64, y: i64>\n %x = func.call @first(%t) : (struct<x: i64, y: i64>) -> i64\n %y = struct.extract %t, y : struct<x: i64, y: i64>\n %r = arith.addi %x, %y : i64\n func.return %r : i64\n}",
        );
        let f: extern "C" fn(i64, i64) -> i64 = function(&orc, "f");
        // the struct is (b, b)
        assert_eq!(f(1, 20), 40);
    }

    #[test]
    fn pointers_load_store_and_step() {
        let orc = jitted(
            "func.func @load(%p: ptr) -> i64 {\n %v = ptr.load %p : i64\n func.return %v : i64\n}\n\
             func.func @store(%p: ptr, %v: i64) {\n ptr.store %v, %p : i64\n func.return\n}\n\
             func.func @at(%p: ptr, %i: index) -> i64 {\n %q = ptr.offset %p, %i : i64\n %v = ptr.load %q : i64\n func.return %v : i64\n}\n\
             func.func @null() -> i1 {\n %p = ptr.null\n %i = ptr.to_int %p : ptr to i64\n %z = arith.constant 0 : i64\n %e = arith.cmpi eq, %i, %z : i64\n func.return %e : i1\n}",
        );
        let store: extern "C" fn(*mut i64, i64) = function(&orc, "store");
        let load: extern "C" fn(*const i64) -> i64 = function(&orc, "load");
        let at: extern "C" fn(*const i64, usize) -> i64 = function(&orc, "at");
        let is_null: extern "C" fn() -> bool = function(&orc, "null");
        let mut data = [0i64; 4];
        store(&mut data[2], 77);
        assert_eq!((data[2], load(&data[2]), at(data.as_ptr(), 2)), (77, 77, 77));
        assert!(is_null());
    }

    #[test]
    fn a_field_is_at_the_offset_the_layout_gives_it() {
        let orc = jitted("func.func @b(%p: ptr) -> i32 {\n %q = ptr.field %p, b : struct<a: i8, b: i32>\n %v = ptr.load %q : i32\n func.return %v : i32\n}");
        #[repr(C)]
        struct S {
            a: i8,
            b: i32,
        }
        let b: extern "C" fn(*const S) -> i32 = function(&orc, "b");
        assert_eq!(b(&S { a: 1, b: 123456 }), 123456);
    }

    #[test]
    fn a_reordered_struct_has_the_layout_the_fields_were_stored_at() {
        // `reorder` puts `b` first: the fields are stored through `ptr.field` (our offsets) and read back as one struct value (LLVM's layout)
        let orc = jitted(
            "func.func @r(%p: ptr) -> i64 {\n %a = arith.constant 1 : i8\n %b = arith.constant 1000 : i64\n %c = arith.constant 2 : i8\n \
             %pa = ptr.field %p, a : struct<reorder, a: i8, b: i64, c: i8>\n ptr.store %a, %pa : i8\n \
             %pb = ptr.field %p, b : struct<reorder, a: i8, b: i64, c: i8>\n ptr.store %b, %pb : i64\n \
             %pc = ptr.field %p, c : struct<reorder, a: i8, b: i64, c: i8>\n ptr.store %c, %pc : i8\n \
             %s = ptr.load %p : struct<reorder, a: i8, b: i64, c: i8>\n \
             %x = struct.extract %s, a : struct<reorder, a: i8, b: i64, c: i8>\n %y = struct.extract %s, b : struct<reorder, a: i8, b: i64, c: i8>\n %z = struct.extract %s, c : struct<reorder, a: i8, b: i64, c: i8>\n \
             %xe = arith.extui %x : i8 to i64\n %ze = arith.extui %z : i8 to i64\n %t = arith.addi %xe, %y : i64\n %r = arith.addi %t, %ze : i64\n func.return %r : i64\n}",
        );
        let r: extern "C" fn(*mut u64) -> i64 = function(&orc, "r");
        let mut buffer = [0u64; 2];
        assert_eq!(r(buffer.as_mut_ptr()), 1003);
    }

    /// A memref argument arrives as its descriptor: allocated pointer, aligned pointer, offset, size, stride.
    type Memref = (*mut f32, *mut f32, i64, i64, i64);

    fn descriptor(data: &mut [f32]) -> Memref {
        (data.as_mut_ptr(), data.as_mut_ptr(), 0, data.len() as i64, 1)
    }

    #[test]
    fn an_affine_loop_with_a_map_runs() {
        let orc = jitted("func.func @shift(%a: memref<16xf32>, %b: memref<16xf32> {mut}) {\n affine.for %i = 0 to 15 {\n %v = affine.load %a[%i + 1] : memref<16xf32>\n affine.store %v, %b[%i] : memref<16xf32>\n }\n func.return\n}");
        let shift: extern "C" fn(*mut f32, *mut f32, i64, i64, i64, *mut f32, *mut f32, i64, i64, i64) = function(&orc, "shift");
        let mut a: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let mut b = vec![-1.0f32; 16];
        let (a0, a1, a2, a3, a4) = descriptor(&mut a);
        let (b0, b1, b2, b3, b4) = descriptor(&mut b);
        shift(a0, a1, a2, a3, a4, b0, b1, b2, b3, b4);
        assert_eq!(&b[..15], &(1..16).map(|i| i as f32).collect::<Vec<_>>()[..]);
        assert_eq!(b[15], -1.0);
    }

    #[test]
    fn affine_min_and_apply_survive_the_trip() {
        let orc = jitted(
            "func.func @tile(%n: index) -> index {\n %c = affine.min #affine.map<(d0) -> (d0 + 4, 10)>(%n)\n %d = affine.apply #affine.map<(d0) -> (d0 * 2)>(%c)\n func.return %d : index\n}",
        );
        let tile: extern "C" fn(usize) -> usize = function(&orc, "tile");
        assert_eq!((tile(3), tile(8)), (14, 20));
    }
}

mod hints {
    use super::*;

    /// The LLVM IR of `src`, after everything MLIR does to it.
    fn ir(src: &str) -> String {
        let compiled = frontend::compile(src, None).unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
        jit::lower(&context, &mut module).expect("lowers");
        crate::orc::llvm_ir(&module).expect("translates")
    }

    fn line<'a>(ir: &'a str, name: &str) -> &'a str {
        ir.lines().find(|l| l.starts_with("define") && l.contains(&format!("@{name}("))).unwrap_or_else(|| panic!("no @{name} in\n{ir}"))
    }

    #[test]
    fn the_modes_of_a_memref_reach_its_aligned_pointer() {
        let text = ir("func.func @fill(%a: memref<8xf32> {mut}, %o: memref<8xf32> {out}, %b: memref<8xf32> {borrow}, %v: f32) {\n %c = arith.constant 0 : index\n memref.store %v, %a[%c] : memref<8xf32>\n memref.store %v, %o[%c] : memref<8xf32>\n func.return\n}");
        let f = line(&text, "fill");
        // descriptors: (allocated, aligned, offset, size, stride) each; the hints are on the aligned pointers, 1, 6 and 11
        assert!(f.contains("ptr %0, ptr noalias captures(none) %1,") || f.contains("ptr noalias captures(none) %1"), "{f}");
        assert!(f.contains("ptr noalias writeonly captures(none) %6"), "{f}");
        assert!(f.contains("ptr readonly captures(none) %11"), "{f}");
    }

    #[test]
    fn a_pure_function_has_no_effects_on_memory_but_what_it_reads() {
        let text = ir("func.func @twice(%x: i64) -> i64 attributes {pure} {\n %y = arith.addi %x, %x : i64\n func.return %y : i64\n}\n\
                       func.func @first(%a: memref<8xf32> {borrow}) -> f32 attributes {pure} {\n %c = arith.constant 0 : index\n %v = memref.load %a[%c] : memref<8xf32>\n func.return %v : f32\n}\n\
                       func.func @impure(%a: memref<8xf32> {mut}, %v: f32) {\n %c = arith.constant 0 : index\n memref.store %v, %a[%c] : memref<8xf32>\n func.return\n}");
        assert!(text.contains("memory(none)"), "{text}");
        assert!(text.contains("memory(argmem: read)"), "{text}");
        // the function that writes says nothing about memory
        let impure = line(&text, "impure");
        assert!(!impure.contains('#'), "{impure}");
    }

    #[test]
    fn pointer_parameters_keep_their_hints() {
        let text = ir("func.func @load(%p: ptr {borrow}) -> i64 {\n %v = ptr.load %p : i64\n func.return %v : i64\n}");
        assert!(line(&text, "load").contains("ptr readonly captures(none) %0"), "{text}");
    }

    #[test]
    fn the_hints_do_not_change_what_runs() {
        let orc = jitted("func.func @fill(%a: memref<4xf32> {mut}, %o: memref<4xf32> {out}, %v: f32) {\n %c = arith.constant 1 : index\n memref.store %v, %a[%c] : memref<4xf32>\n memref.store %v, %o[%c] : memref<4xf32>\n func.return\n}");
        type Memref = (*mut f32, *mut f32, i64, i64, i64);
        let fill: extern "C" fn(*mut f32, *mut f32, i64, i64, i64, *mut f32, *mut f32, i64, i64, i64, f32) = function(&orc, "fill");
        let (mut a, mut o) = ([0.0f32; 4], [0.0f32; 4]);
        let d = |s: &mut [f32; 4]| -> Memref { (s.as_mut_ptr(), s.as_mut_ptr(), 0, 4, 1) };
        let (a0, a1, a2, a3, a4) = d(&mut a);
        let (o0, o1, o2, o3, o4) = d(&mut o);
        fill(a0, a1, a2, a3, a4, o0, o1, o2, o3, o4, 7.5);
        assert_eq!((a[1], o[1]), (7.5, 7.5));
    }
}

mod attributes {
    use super::*;

    /// Source through our passes, MLIR's parser, and printed back by MLIR: what MLIR holds.
    fn held(src: &str) -> String {
        let compiled = frontend::compile(src, None).unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}:\n{}", compiled.text()));
        module.as_operation().to_string()
    }

    #[test]
    fn every_kind_of_attribute_arrives_with_its_value_and_type() {
        let text = held(
            "func.func private @ext(i32) -> i32\n\
             func.func @f(%a: i32, %x: f32) -> i32 {\n \
             %c = arith.constant 1 : i32\n %h = arith.constant 2.5 : f32\n %v = arith.constant dense<[1, 2, 3, 4]> : vector<4xi32>\n \
             %s = arith.addi %a, %c {note = \"hi\", count = 3 : i64, small = 7 : i8, ratio = 1.5 : f32, flag, list = [1, 2], inner = {x = 2 : index}} : i32\n \
             %m = memref.alloca() {alignment = 16 : i64} : memref<4xf32>\n %i = arith.constant 0 : index\n %y = arith.addf %x, %h : f32\n memref.store %y, %m[%i] : memref<4xf32>\n \
             %e = vector.extract %v[0] : i32 from vector<4xi32>\n %t = arith.addi %s, %e : i32\n \
             %r = func.call @ext(%t) : (i32) -> i32\n func.return %r : i32\n}",
        );
        for expected in [
            "func.func private @ext(i32) -> i32",
            "arith.constant 1 : i32",
            "arith.constant 2.500000e+00 : f32",
            "dense<[1, 2, 3, 4]> : vector<4xi32>",
            "note = \"hi\"",
            "count = 3 : i64",
            "small = 7 : i8",
            "ratio = 1.500000e+00 : f32",
            "flag",
            "list = [1, 2]",
            "inner = {x = 2 : index}",
            "alignment = 16 : i64",
            "call @ext",
        ] {
            assert!(text.contains(expected), "missing `{expected}` in\n{text}");
        }
    }

    #[test]
    fn the_target_and_the_alignment_of_an_access_arrive() {
        let compiled = frontend::compile("func.func @f(%p: ptr, %v: i32) -> i32 {\n ptr.store %v, %p {align = 1} : i32\n %x = ptr.load %p {align = 2} : i32\n func.return %x : i32\n}", Some("aarch64-unknown-linux-gnu")).unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}:
{}", compiled.text()));
        jit::lower(&context, &mut module).expect("lowers");
        let ir = crate::orc::llvm_ir(&module).expect("translates");
        assert!(ir.contains("target triple = \"aarch64-unknown-linux-gnu\""), "{ir}");
        assert!(ir.contains("store i32 %1, ptr %0, align 1") && ir.contains("load i32, ptr %0, align 2"), "{ir}");
    }
}

mod shared {
    use super::*;

    /// Attributes are interned: ops with equal attributes hold one dictionary. Converting the attributes of one op must not leave another
    /// (or change it) when they share.
    #[test]
    fn ops_that_share_attributes_each_get_them_converted() {
        let compiled = frontend::compile(
            "func.func @one(%a: memref<8xf32> {mut}, %v: f32) {\n %c = arith.constant 0 : index\n memref.store %v, %a[%c] : memref<8xf32>\n func.return\n}\n\
             func.func @two(%a: memref<8xf32> {mut}, %v: f32) {\n %c = arith.constant 0 : index\n memref.store %v, %a[%c] : memref<8xf32>\n func.return\n}\n\
             func.func @three(%p: memref<8xf32> {borrow}, %q: memref<8xf32> {borrow}) -> f32 attributes {pure} {\n %c = arith.constant 0 : index\n %v = memref.load %p[%c] : memref<8xf32>\n %w = memref.load %q[%c] : memref<8xf32>\n %r = arith.addf %v, %w : f32\n func.return %r : f32\n}\n\
             func.func @four(%p: memref<8xf32> {borrow}, %q: memref<8xf32> {borrow}) -> f32 attributes {pure} {\n %c = arith.constant 0 : index\n %v = memref.load %p[%c] : memref<8xf32>\n %w = memref.load %q[%c] : memref<8xf32>\n %r = arith.addf %v, %w : f32\n func.return %r : f32\n}",
            None,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}:
{}", compiled.text()));
        jit::lower(&context, &mut module).expect("lowers");
        let ir = crate::orc::llvm_ir(&module).expect("translates");
        let define = |name: &str| ir.lines().find(|l| l.starts_with("define") && l.contains(&format!("@{name}("))).unwrap_or_else(|| panic!("no @{name}\n{ir}")).to_owned();
        for name in ["one", "two"] {
            assert!(define(name).contains("ptr noalias captures(none) %1"), "{}", define(name));
        }
        for name in ["three", "four"] {
            let f = define(name);
            assert!(f.contains("ptr readonly captures(none) %1") && f.contains("ptr readonly captures(none) %6"), "{f}");
            assert!(f.contains('#'), "no function attributes (memory effects) on @{name}: {f}");
        }
        assert_eq!(ir.lines().filter(|l| l.starts_with("attributes #") && l.ends_with("= { memory(argmem: read) }")).count(), 1, "one attribute group, shared by both:\n{ir}");
    }
}

/// The bridge builds MLIR with its builder API: nothing in it writes MLIR text and parses it back.
#[test]
fn no_text_is_parsed() {
    for (file, source) in [("build.rs", include_str!("build.rs")), ("jit.rs", include_str!("jit.rs")), ("orc.rs", include_str!("orc.rs"))] {
        for forbidden in ["Attribute::parse", "Type::parse", "Module::parse", "parse_pass_pipeline", "Writer::", "DumpOptions"] {
            assert!(!source.contains(forbidden), "{file} uses {forbidden}");
        }
    }
}

/// What MLIR wants on an op is the op's dialect's to say (`mlir_op_attrs`): the bridge converts what it is told and names no op.
#[test]
fn the_bridge_knows_no_op_names() {
    let source = include_str!("build.rs");
    for prefix in ["\"arith.", "\"cf.", "\"memref.", "\"vector.", "\"affine.", "\"func.", "\"scf."] {
        assert!(!source.contains(prefix), "build.rs names an op ({prefix}...)");
    }
}

mod fork {
    use super::*;
    use melior::ir::operation::OperationLike;

    const PROGRAM: &str = "func.func @shift(%a: memref<16xf32>, %b: memref<16xf32> {mut}) {\n affine.for %i = 0 to 15 {\n %v = affine.load %a[%i + 1] : memref<16xf32>\n affine.store %v, %b[%i] : memref<16xf32>\n }\n func.return\n}\n\
         func.func @field(%p: ptr) -> i32 {\n %q = ptr.field %p, b : struct<a: i8, b: i32>\n %v = ptr.load %q : i32\n func.return %v : i32\n}";

    #[test]
    fn building_mlir_leaves_the_ir_as_it_was() {
        let compiled = frontend::compile(PROGRAM, None).unwrap_or_else(|e| panic!("{e}"));
        let before = compiled.text();
        let context = jit::context();
        crate::build::build(&context, &compiled).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(compiled.text(), before, "building the MLIR changed the IR");
    }

    #[test]
    fn the_vm_lowering_after_the_mlir_build_needs_no_copy() {
        let context = jit::context();
        let both = frontend::compile_both(&context, PROGRAM, None).unwrap_or_else(|e| panic!("{e}"));
        // the MLIR module has the structured loop and the `llvm` ops...
        let mlir = both.mlir.as_operation().to_string();
        assert!(mlir.contains("affine.for") && mlir.contains("llvm.getelementptr"), "{mlir}");
        // ...and the IR was lowered in place for the VM: blocks and branches, no loop, no `ptr.field`
        let vm = both.vm.text();
        assert!(!vm.contains("affine.") && !vm.contains("ptr.field") && vm.contains("cf.br"), "{vm}");
    }

    #[test]
    fn the_jit_runs_what_was_built_before_the_vm_lowering() {
        let context = jit::context();
        let mut both = frontend::compile_both(&context, PROGRAM, None).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut both.mlir).expect("lowers");
        let orc = OrcJit::new().expect("a JIT");
        orc.add_module(&both.mlir, 2).expect("adds");
        #[repr(C)]
        struct S {
            a: i8,
            b: i32,
        }
        let field: extern "C" fn(*const S) -> i32 = function(&orc, "field");
        assert_eq!(field(&S { a: 1, b: 777 }), 777);
    }
}


mod runtime {
    use super::*;
    use dark_lang_common::runtime::{ENTRY_SUFFIX, Runtime, Tier};
    use std::sync::Arc;

    #[test]
    fn the_jit_resolves_the_runtime_symbols_to_the_same_addresses() {
        let rt = Runtime::new();
        let table = rt.add_dense("table", 4, 4, &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0]).unwrap();
        let f = rt.declare_function("f").unwrap();
        let orc = OrcJit::new().expect("a JIT");
        assert_eq!(orc.publish(&rt).unwrap(), 2);
        assert_eq!(orc.publish(&rt).unwrap(), 0, "published once");
        assert_eq!(orc.lookup("table").unwrap(), rt.data_address(table).unwrap());
        assert_eq!(orc.lookup(&format!("f{ENTRY_SUFFIX}")).unwrap(), rt.entry_cell(f));
        // later additions are published by the next call
        rt.add_data("later", &[1], 1).unwrap();
        assert_eq!(orc.publish(&rt).unwrap(), 1);
    }

    #[test]
    fn native_code_sees_an_entry_patched_by_another_thread() {
        let rt = Arc::new(Runtime::new());
        let f = rt.declare_function("callee").unwrap();
        rt.set_entry(f, 0x1111, Tier::Vm);
        let orc = jitted("func.func @read(%p: ptr) -> i64 {\n %v = ptr.load %p : i64\n func.return %v : i64\n}");
        let read: extern "C" fn(usize) -> i64 = function(&orc, "read");
        let cell = rt.entry_cell(f);
        assert_eq!(read(cell), 0x1111);
        let patcher = {
            let rt = rt.clone();
            std::thread::spawn(move || assert!(rt.patch_entry(f, 0x1111, 0x2222)))
        };
        patcher.join().unwrap();
        assert_eq!(read(cell), 0x2222);
    }
}

mod globals {
    use super::*;
    use dark_lang_common::runtime::Runtime;

    /// Source through the MLIR build with a shared runtime, published to a JIT.
    fn run(src: &str, rt: &Runtime) -> OrcJit {
        let compiled = frontend::compile(src, None).unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build_with(&context, &compiled, Some(rt)).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut module).expect("lowers");
        let orc = OrcJit::new().expect("a JIT");
        orc.publish(rt).expect("publishes");
        orc.add_module(&module, 2).expect("adds");
        orc
    }

    #[test]
    fn a_global_is_in_the_runtime_and_the_code_reads_it_by_symbol() {
        let rt = Runtime::new();
        let orc = run(
            "ptr.global @table {bytes = 16, constant} = dense<[10, 20, 30, 40]> : tensor<4xi32>\n\
             func.func @third() -> i32 {\n %a = ptr.global_address @table\n %i = arith.constant 2 : index\n %p = ptr.offset %a, %i : i32\n %v = ptr.load %p : i32\n func.return %v : i32\n}",
            &rt,
        );
        let id = match rt.lookup("table") {
            Some(dark_lang_common::runtime::Symbol::Data(d)) => d,
            other => panic!("{other:?}"),
        };
        assert_eq!(&rt.data_bytes(id).unwrap()[8..12], &30i32.to_le_bytes());
        let third: extern "C" fn() -> i32 = function(&orc, "third");
        assert_eq!(third(), 30);
    }

    #[test]
    fn a_writable_global_is_shared_with_the_host() {
        let rt = Runtime::new();
        let orc = run(
            "ptr.global @counter {bytes = 8}\n\
             func.func @bump() -> i64 {\n %a = ptr.global_address @counter\n %v = ptr.load %a : i64\n %one = arith.constant 1 : i64\n %n = arith.addi %v, %one : i64\n ptr.store %n, %a : i64\n func.return %n : i64\n}",
            &rt,
        );
        let id = match rt.lookup("counter") {
            Some(dark_lang_common::runtime::Symbol::Data(d)) => d,
            other => panic!("{other:?}"),
        };
        let cell = rt.data_address(id).unwrap() as *mut i64;
        unsafe { cell.write(41) };
        let bump: extern "C" fn() -> i64 = function(&orc, "bump");
        assert_eq!(bump(), 42);
        assert_eq!(unsafe { cell.read() }, 42);
    }

    #[test]
    fn a_memref_global_goes_through_the_normal_lowering_into_the_runtime() {
        let rt = Runtime::new();
        let orc = run(
            "memref.global @t {constant} : memref<2xf32> = dense<[1.5, 2.5]> : tensor<2xf32>\n\
             func.func @second() -> f32 {\n %g = memref.get_global @t : memref<2xf32>\n %i = arith.constant 1 : index\n %v = memref.load %g[%i] : memref<2xf32>\n func.return %v : f32\n}",
            &rt,
        );
        let second: extern "C" fn() -> f32 = function(&orc, "second");
        assert_eq!(second(), 2.5);
    }
}

mod cells {
    use super::*;
    use dark_lang_common::runtime::{Runtime, Tier};
    use dark_lang_dil::vm::boxed::RawValue;

    unsafe extern "C" fn double(args: *mut RawValue, ret: *mut RawValue) {
        unsafe { (*ret).lo = (*args).lo * 2 };
    }
    unsafe extern "C" fn triple(args: *mut RawValue, ret: *mut RawValue) {
        unsafe { (*ret).lo = (*args).lo * 3 };
    }

    #[test]
    fn a_call_goes_through_the_entry_cell_and_follows_a_patch() {
        let rt = Runtime::new();
        let f = rt.declare_function("callee").unwrap();
        rt.set_entry(f, double as usize, Tier::Vm);
        let compiled = frontend::compile(
            "func.func private @callee(i64) -> i64 attributes {runtime}\n\
             func.func @caller(%a: i64) -> i64 {\n %r = func.call @callee(%a) : (i64) -> i64\n func.return %r : i64\n}",
            None,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build_with(&context, &compiled, Some(&rt)).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut module).expect("lowers");
        let orc = OrcJit::new().expect("a JIT");
        orc.publish(&rt).unwrap();
        orc.add_module(&module, 2).expect("adds");
        let caller: extern "C" fn(i64) -> i64 = function(&orc, "caller");
        assert_eq!(caller(7), 14);
        assert!(rt.patch_entry(f, double as usize, triple as usize));
        assert_eq!(caller(7), 21, "the next call takes the patched entry");
    }
}

mod tiering {
    use super::*;
    use crate::tier::{Outcome, Policy, Tiering};
    use dark_lang_common::runtime::{Runtime, Tier};
    use dark_lang_dil::vm::boxed::{BoxedFn, RawValue};
    use std::time::Duration;

    const PROGRAM: &str = "func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}\n\
        func.func @hot(%a: i64) -> i64 attributes {\"force-jit\"} {\n %two = arith.constant 2 : i64\n %r = arith.muli %a, %two : i64\n func.return %r : i64\n}";

    /// Stands in for the VM's interpreter, as a boxed entry: `x + 1000`, so a call that is still in the VM can be told from a native one.
    unsafe extern "C" fn in_the_vm(args: *mut RawValue, ret: *mut RawValue) {
        unsafe { (*ret).lo = (*args).lo + 1000 };
    }

    /// A call through the entry cell, the boxed way.
    fn call(t: &Tiering, name: &str, x: i64) -> i64 {
        let entry = t.called(t.id(name).unwrap());
        let f: BoxedFn = unsafe { std::mem::transmute(entry) };
        let (mut args, mut ret) = ([RawValue { lo: x as u64, hi: 0 }; 2], RawValue::default());
        unsafe { f(args.as_mut_ptr(), &mut ret) };
        ret.lo as i64
    }

    #[test]
    fn a_function_moves_to_native_code_after_the_threshold() {
        let rt = Arc::new(Runtime::new());
        let t = Tiering::start(rt.clone(), PROGRAM, None, Policy { threshold: 10, level: 2 }).unwrap_or_else(|e| panic!("{e}"));
        let inc = t.id("inc").unwrap();
        rt.set_entry(inc, in_the_vm as usize, Tier::Vm);
        for _ in 0..9 {
            assert_eq!(call(&t, "inc", 1), 1001);
        }
        assert_eq!(rt.tier(inc), Tier::Vm, "below the threshold");
        // the tenth call is the one that hands it over; it still runs in the VM
        assert_eq!(call(&t, "inc", 1), 1001);
        assert!(t.wait_idle(Duration::from_secs(60)));
        assert_eq!(t.outcome(inc), Some(Outcome::Native));
        assert_eq!(call(&t, "inc", 1), 2, "the next call is native");
    }

    #[test]
    fn force_jit_compiles_at_once_with_no_counting() {
        let rt = Arc::new(Runtime::new());
        let t = Tiering::start(rt.clone(), PROGRAM, None, Policy { threshold: u32::MAX, level: 2 }).unwrap_or_else(|e| panic!("{e}"));
        let hot = t.id("hot").unwrap();
        assert!(t.wait_idle(Duration::from_secs(60)));
        assert_eq!(rt.tier(hot), Tier::Native);
        assert_eq!(call(&t, "hot", 21), 42);
        assert_eq!(rt.tier(t.id("inc").unwrap()), Tier::Declared, "the other one is left alone");
    }

    #[test]
    fn many_threads_hand_a_function_over_once() {
        let rt = Arc::new(Runtime::new());
        let t = Arc::new(Tiering::start(rt.clone(), PROGRAM, None, Policy { threshold: 50, level: 1 }).unwrap_or_else(|e| panic!("{e}")));
        let inc = t.id("inc").unwrap();
        rt.set_entry(inc, in_the_vm as usize, Tier::Vm);
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let t = t.clone();
                std::thread::spawn(move || {
                    for _ in 0..2000 {
                        let r = call(&t, "inc", 1);
                        assert!(r == 1001 || r == 2, "{r}");
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert!(t.wait_idle(Duration::from_secs(60)));
        assert_eq!(t.outcome(inc), Some(Outcome::Native));
        assert_eq!(rt.tier(inc), Tier::Native);
        assert_eq!(call(&t, "inc", 1), 2);
    }

    #[test]
    fn a_program_that_does_not_compile_does_not_start() {
        let rt = Arc::new(Runtime::new());
        assert!(Tiering::start(rt, "func.func @f( {", None, Policy::default()).is_err());
    }
}

mod archives {
    use super::*;
    use crate::orc::ArchiveLoader;
    use dark_lang_dil::vm::{Value, Vm};
    use std::process::Command;

    /// Builds `libt.a` from C with the system compiler; `None` when there is no `cc` or `ar`.
    fn archive(dir: &std::path::Path) -> Option<String> {
        std::fs::create_dir_all(dir).ok()?;
        let source = dir.join("t.c");
        std::fs::write(&source, "#include <string.h>\nlong add3(long a) { return a + 3; }\nlong len_plus(const char *s, long k) { return (long)strlen(s) + k + add3(0); }\n").ok()?;
        let object = dir.join("t.o");
        let compiled = Command::new("cc").args(["-c", "-O1", "-fPIC"]).arg(&source).arg("-o").arg(&object).status().ok()?;
        let archive = dir.join("libt.a");
        let _ = std::fs::remove_file(&archive);
        let archived = Command::new("ar").arg("rcs").arg(&archive).arg(&object).status().ok()?;
        (compiled.success() && archived.success()).then(|| archive.to_string_lossy().into_owned())
    }

    #[test]
    fn a_static_archive_is_linked_by_orc_and_called() {
        let dir = std::env::temp_dir().join(format!("dark-archive-{}", std::process::id()));
        let Some(path) = archive(&dir) else {
            eprintln!("no cc/ar: skipped");
            return;
        };
        let vm = Vm::new();
        // without a loader the archive cannot be opened, and the error says why
        let declaration = format!("func.func private @add3(i64) -> i64 attributes {{lib = \"{path}\"}}");
        assert!(vm.add_source(&declaration, None).unwrap_err().contains("object loader"));

        vm.set_object_loader(std::sync::Arc::new(ArchiveLoader { jit: std::sync::Arc::new(OrcJit::new().expect("a JIT")) }));
        let text = vm.add_data("text", b"abcd\0").unwrap();
        vm.add_source(
            &format!(
                "{declaration}\nfunc.func private @len_plus(ptr, i64) -> i64 attributes {{lib = \"{path}\"}}\n\
                 func.func @go(%n: i64) -> i64 {{\n %r = func.call @add3(%n) : (i64) -> i64\n func.return %r : i64\n}}"
            ),
            None,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(vm.call("add3", &[Value::Int(5)]), Ok(Value::Int(8)));
        assert_eq!(vm.call("go", &[Value::Int(10)]), Ok(Value::Int(13)));
        // a member that calls libc (`strlen`) and another function of the archive
        assert_eq!(vm.call("len_plus", &[text.clone(), Value::Int(100)]), Ok(Value::Int(107)));
        assert!(vm.add_source("func.func private @nope(i64) -> i64 attributes {lib = \"/no/such/file.a\"}", None).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn native_code_calls_the_archive_through_the_shared_jit() {
        use crate::tier::{Outcome, Policy, Tiering};
        use dark_lang_common::runtime::Tier;
        use std::time::Duration;
        let dir = std::env::temp_dir().join(format!("dark-archive-shared-{}", std::process::id()));
        let Some(path) = archive(&dir) else {
            eprintln!("no cc/ar: skipped");
            return;
        };
        let jit = std::sync::Arc::new(OrcJit::new().expect("a JIT"));
        let vm = Vm::new();
        vm.set_object_loader(std::sync::Arc::new(ArchiveLoader { jit: jit.clone() }));
        let source = format!(
            "func.func private @add3(i64) -> i64 attributes {{lib = \"{path}\"}}\n\
             func.func @go(%n: i64) -> i64 attributes {{\"force-jit\"}} {{\n %r = func.call @add3(%n) : (i64) -> i64\n func.return %r : i64\n}}"
        );
        vm.add_source(&source, None).unwrap_or_else(|e| panic!("{e}"));
        let go = vm.function_id("go").unwrap();
        assert_eq!(vm.call("go", &[Value::Int(1)]), Ok(Value::Int(4)), "interpreted, the archive reached through the VM");
        let tiering = std::sync::Arc::new(Tiering::start_with(vm.runtime().clone(), Some(jit), &source, None, Policy::default()).unwrap_or_else(|e| panic!("{e}")));
        assert!(tiering.wait_idle(Duration::from_secs(60)));
        assert_eq!(tiering.outcome(go), Some(Outcome::Native), "{:?}", tiering.outcome(go));
        assert_eq!(vm.runtime().tier(go), Tier::Native);
        assert_eq!(vm.call("go", &[Value::Int(10)]), Ok(Value::Int(13)), "native code called the archive");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_constructors_of_an_archive_run_when_it_is_loaded() {
        let dir = std::env::temp_dir().join(format!("dark-archive-ctor-{}", std::process::id()));
        if std::fs::create_dir_all(&dir).is_err() {
            return;
        }
        let source = dir.join("c.c");
        std::fs::write(&source, "long counter = 1;\n__attribute__((constructor)) static void boot(void) { counter = 41; }\nlong read_counter(void) { return counter + 1; }\n").unwrap();
        let object = dir.join("c.o");
        let archive = dir.join("libc2.a");
        let _ = std::fs::remove_file(&archive);
        let built = Command::new("cc").args(["-c", "-O1", "-fPIC"]).arg(&source).arg("-o").arg(&object).status().map(|s| s.success()).unwrap_or(false)
            && Command::new("ar").arg("rcs").arg(&archive).arg(&object).status().map(|s| s.success()).unwrap_or(false);
        if !built {
            eprintln!("no cc/ar: skipped");
            return;
        }
        let jit = match OrcJit::with_platform() {
            Ok(jit) => std::sync::Arc::new(jit),
            Err(why) => {
                eprintln!("no ORC platform here ({why}): skipped");
                return;
            }
        };
        assert!(jit.has_platform());
        let vm = Vm::new();
        vm.set_object_loader(std::sync::Arc::new(ArchiveLoader { jit }));
        vm.add_source(&format!("func.func private @read_counter() -> i64 attributes {{lib = \"{}\"}}", archive.display()), None).unwrap_or_else(|e| panic!("{e}"));
        // `counter` starts at 1; the constructor made it 41; the function adds one
        assert_eq!(vm.call("read_counter", &[]), Ok(Value::Int(42)));
        let _ = std::fs::remove_dir_all(dir);
    }
}

mod boxed_entries {
    use super::*;
    use crate::tier::{Policy, Tiering};
    use dark_lang_dil::vm::{Value, Vm};
    use std::time::Duration;

    const TYPED: &str = "func.func @narrow(%a: i8, %b: i8) -> i8 attributes {\"force-jit\"} {\n %r = arith.addi %a, %b : i8\n func.return %r : i8\n}\n\
        func.func @single(%a: f32, %b: f32) -> f32 attributes {\"force-jit\"} {\n %r = arith.mulf %a, %b : f32\n func.return %r : f32\n}\n\
        func.func @half(%a: f16, %b: f16) -> f16 attributes {\"force-jit\"} {\n %r = arith.addf %a, %b : f16\n func.return %r : f16\n}\n\
        func.func @wide(%a: i128, %b: i128) -> i128 attributes {\"force-jit\"} {\n %r = arith.muli %a, %b : i128\n func.return %r : i128\n}\n\
        func.func @flag(%a: i32, %b: i32) -> i1 attributes {\"force-jit\"} {\n %r = arith.cmpi slt, %a, %b : i32\n func.return %r : i1\n}";

    #[test]
    fn interpreted_and_native_agree_for_every_kind_of_argument() {
        let interpreted = Vm::new();
        interpreted.add_source(TYPED, None).unwrap();
        let compiled = Vm::new();
        compiled.add_source(TYPED, None).unwrap();
        let tiering = Tiering::start(compiled.runtime().clone(), TYPED, None, Policy { threshold: u32::MAX, level: 1 }).unwrap_or_else(|e| panic!("{e}"));
        assert!(tiering.wait_idle(Duration::from_secs(60)));
        for name in ["narrow", "single", "half", "wide", "flag"] {
            let id = compiled.function_id(name).unwrap();
            assert_eq!(compiled.runtime().tier(id), dark_lang_common::runtime::Tier::Native, "{name}: {:?}", tiering.outcome(id));
        }
        let big = |n: i128| Value::Wide(std::sync::Arc::new(rug::Integer::from(n).keep_bits(128)));
        let cases: Vec<(&str, Vec<Value>)> = vec![
            ("narrow", vec![Value::Int(200), Value::Int(100)]),
            ("narrow", vec![Value::Int(127), Value::Int(1)]),
            ("single", vec![Value::Float(0.1f32 as f64), Value::Float(3.0)]),
            ("half", vec![Value::Float(60000.0), Value::Float(10000.0)]),
            ("half", vec![Value::Float(1.0), Value::Float(2f64.powi(-12))]),
            ("wide", vec![big(1 << 100), big(3)]),
            ("wide", vec![big(-5), big(7)]),
            ("flag", vec![Value::Int(-1), Value::Int(0)]),
            ("flag", vec![Value::Int(5), Value::Int(5)]),
        ];
        for (name, args) in cases {
            let a = interpreted.call(name, &args).unwrap_or_else(|e| panic!("{name}: {e}"));
            let b = compiled.call(name, &args).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(a, b, "{name}({args:?}): interpreted {a:?}, native {b:?}");
        }
    }

    #[test]
    fn native_code_calls_a_function_that_is_still_interpreted() {
        // `leaf` runs in the VM; the JIT's `caller` reaches it through its cell, which holds the VM's boxed entry
        let vm = Vm::new();
        vm.add_source("func.func @leaf(%x: i64) -> i64 {\n %two = arith.constant 2 : i64\n %r = arith.muli %x, %two : i64\n func.return %r : i64\n}", None).unwrap();
        let compiled = frontend::compile(
            "func.func private @leaf(i64) -> i64 attributes {runtime}\n\
             func.func @caller(%a: i64) -> i64 {\n %r = func.call @leaf(%a) : (i64) -> i64\n %one = arith.constant 1 : i64\n %s = arith.addi %r, %one : i64\n func.return %s : i64\n}",
            None,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let context = jit::context();
        let mut module = crate::build::build_with(&context, &compiled, Some(vm.runtime())).unwrap_or_else(|e| panic!("{e}"));
        jit::lower(&context, &mut module).expect("lowers");
        let orc = OrcJit::new().expect("a JIT");
        orc.publish(vm.runtime()).unwrap();
        orc.add_module(&module, 2).expect("adds");
        let caller: extern "C" fn(i64) -> i64 = function(&orc, "caller");
        assert_eq!(caller(20), 41, "2 * 20 + 1: the multiplication ran in the VM, called from native code");
    }
}
