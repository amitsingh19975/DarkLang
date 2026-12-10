//! The builder makes what the parser makes: its output parses back, to the same text.

use crate::{
    builder::prelude::*,
    testing::convert::{dump, round_trip},
};

/// The text of what was built, which must be a fixed point of parse-and-print.
fn text(b: Builder) -> String {
    let built = b
        .finish()
        .unwrap_or_else(|e| panic!("the build failed:\n{e}"));
    let text = built.text();
    let again = dump(&text);
    assert_eq!(
        text, again,
        "what was built does not print the way it parses"
    );
    text
}

fn failure(b: Builder) -> BuildErrors {
    match b.finish() {
        Ok(built) => panic!("expected errors, built:\n{built}"),
        Err(e) => e,
    }
}

mod functions {
    use super::*;

    #[test]
    fn a_function_with_arguments_and_a_result() {
        let mut b = Builder::new();
        let i64 = b.i64();
        b.func("add")
            .arg("a", i64)
            .arg("b", i64)
            .returns(&[i64])
            .define(|b, a| b.addi(a[0], a[1]));
        assert_eq!(
            text(b),
            "func.func @add(%a: i64, %b: i64) -> i64 {\n  %0 = arith.addi %a, %b : i64\n  func.return %0 : i64\n}\n"
        );
    }

    #[test]
    fn it_prints_what_the_parser_would_make_of_the_same_function() {
        let mut b = Builder::new();
        let i64 = b.i64();
        b.func("add")
            .arg("a", i64)
            .arg("b", i64)
            .returns(&[i64])
            .define(|b, a| b.addi(a[0], a[1]));
        let built = text(b);
        let parsed = round_trip(
            "func.func @add(%a: i64, %b: i64) -> i64 {\n %0 = arith.addi %a, %b : i64\n func.return %0 : i64\n}",
        );
        assert_eq!(built, parsed);
    }

    #[test]
    fn a_function_with_nothing_to_return_gets_its_return() {
        let mut b = Builder::new();
        b.func("nop").define(|_, _| ());
        assert_eq!(text(b), "func.func @nop() {\n  func.return\n}\n");
    }

    #[test]
    fn declarations_and_visibility() {
        let mut b = Builder::new();
        let f32 = b.f32();
        b.func("external")
            .arg("x", f32)
            .returns(&[f32])
            .private()
            .declare();
        assert_eq!(text(b), "func.func private @external(f32) -> f32\n");
    }

    #[test]
    fn calls_check_and_infer() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let callee = b
            .func("id")
            .arg("x", i32)
            .returns(&[i32])
            .define(|_, a| a[0]);
        b.func("main").returns(&[i32]).define(|b, _| {
            let c = b.const_int(i32, 7);
            b.call(&callee, &[c]).one()
        });
        let t = text(b);
        assert!(t.contains("func.call @id(%0) : (i32) -> (i32)"), "{t}");
    }

    #[test]
    fn a_call_may_come_before_its_callee_is_defined() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let later = b.func("later").arg("x", i32).returns(&[i32]).declare();
        b.func("first")
            .arg("x", i32)
            .returns(&[i32])
            .define(|b, a| b.call(&later, &[a[0]]).one());
        b.func("later_again").define(|_, _| ());
        let t = text(b);
        assert!(t.contains("func.func @later(i32) -> i32"), "{t}");
    }

    #[test]
    fn generic_functions() {
        let mut b = Builder::new();
        let (i32, f32) = (b.i32(), b.f32());
        let id = {
            let mut f = b.func("id");
            let t = f.generic("T", "type");
            f.arg("x", t).returns(&[t]);
            f.define(|_, a| a[0])
        };
        b.func("main").arg("x", i32).arg("y", f32).define(|b, a| {
            b.call(&id, &[a[0]]);
            b.call_with(&id, &[CalleeArg::Type(b.f32())], &[a[1]]);
        });
        let t = text(b);
        assert!(t.contains("func.func @id(%x: !gen.t<0>) -> !gen.t<0>"), "{t}");
        assert!(t.contains("func.call @id<f32>"), "{t}");
    }

    #[test]
    fn nested_modules_and_calls_into_them() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let (_, inner) = b.module_op("lib", |b| {
            b.func("one")
                .returns(&[i32])
                .define(|b, _| b.const_int(i32, 1))
        });
        b.func("main")
            .returns(&[i32])
            .define(|b, _| b.call(&inner, &[]).one());
        let t = text(b);
        assert!(t.contains("module @lib {"), "{t}");
        assert!(t.contains("func.call @lib::@one()"), "{t}");
    }
}

mod handles {
    use super::*;

    #[test]
    fn a_types_handle_does_not_borrow_the_builder() {
        let mut b = Builder::new();
        let t = b.types();
        b.func("f")
            .arg("n", t.index())
            .arg("v", t.tensor(&[4], t.f32()))
            .define(|_, _| ());
        let text = text(b);
        assert!(
            text.contains("func.func @f(%n: index, %v: tensor<4xf32>)"),
            "{text}"
        );
    }

    #[test]
    fn types_can_be_taken_apart() {
        let b = Builder::new();
        let (f32, i8) = (b.f32(), b.i8());
        let t = b.tensor(&[4, -1], f32);
        assert_eq!(
            b.kind(t),
            TyKind::Tensor {
                elem: f32,
                dims: vec![Dim::Fixed(4), Dim::Dynamic]
            }
        );
        assert_eq!(b.element(t), f32);
        assert!(b.is_int_like(i8) && b.is_float_like(f32) && !b.is_float_like(i8));
        assert_eq!(b.type_string(t), "tensor<4x?xf32>");
        assert_eq!(b.tensor(&[4, -1], f32), t, "equal types are one type");
    }

    #[test]
    fn symbols_are_linked_like_parsed_ones() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.module_op("lib", |b| {
            b.func("one")
                .returns(&[i32])
                .define(|b, _| b.const_int(i32, 1));
        });
        let built = b.finish().unwrap();
        let m = &built.module;
        let lib = m.module_block();
        let table = m.block_ops(lib).next().unwrap();
        let name = m.intern_ident("one");
        assert!(m.symbols.lookup(table, name).is_some());
    }
}

mod dialects {
    use super::*;

    /// Builds with `build` and also parses `source`: both must print the same.
    fn same_as(source: &str, build: impl FnOnce(&mut Builder)) {
        let mut b = Builder::new();
        build(&mut b);
        assert_eq!(text(b), round_trip(source));
    }

    #[test]
    fn constants_of_every_kind() {
        same_as(
            "func.func @c() {\n %0 = arith.constant 42 : i32\n %1 = arith.constant 1.5 : f32\n %2 = arith.constant true\n %3 = arith.constant 7 : index\n %4 = arith.constant -3 : i8\n func.return\n}",
            |b| {
                let (i32, f32, i8) = (b.i32(), b.f32(), b.i8());
                b.func("c").define(|b, _| {
                    b.const_int(i32, 42);
                    b.const_float(f32, 1.5);
                    b.const_bool(true);
                    b.const_index(7);
                    b.const_int(i8, -3);
                });
            },
        );
    }

    #[test]
    fn dense_constants() {
        same_as(
            "func.func @d() {\n %0 = arith.constant dense<[1.0, 2.0]> : tensor<2xf32>\n %1 = arith.constant dense<0> : tensor<4xi32>\n func.return\n}",
            |b| {
                let (f32, i32) = (b.f32(), b.i32());
                let (t2, t4) = (b.tensor(&[2], f32), b.tensor(&[4], i32));
                b.func("d").define(|b, _| {
                    b.const_attr(Attr::DenseFloats(t2, vec![1.0, 2.0]));
                    b.const_attr(Attr::SplatInt(t4, 0.into()));
                });
            },
        );
    }

    #[test]
    fn integer_float_compare_select_and_casts() {
        same_as(
            "func.func @m(%a: i32, %f: f32) -> i64 {\n %0 = arith.addi %a, %a : i32\n %1 = arith.negf %f : f32\n %2 = arith.cmpi slt, %0, %a : i32\n %3 = arith.cmpf olt, %1, %f : f32\n %4 = arith.select %2, %0, %a : i32\n %5 = arith.extsi %4 : i32 to i64\n %6 = arith.sitofp %5 : i64 to f64\n %7 = arith.truncf %6 : f64 to f32\n %8 = arith.index_cast %5 : i64 to index\n func.return %5 : i64\n}",
            |b| {
                let (i32, i64, f32, f64) = (b.i32(), b.i64(), b.f32(), b.f64());
                let index = b.index();
                b.func("m")
                    .arg("a", i32)
                    .arg("f", f32)
                    .returns(&[i64])
                    .define(|b, x| {
                        let s = b.addi(x[0], x[0]);
                        let n = b.negf(x[1]);
                        let lt = b.cmpi(IntPredicate::Slt, s, x[0]);
                        b.cmpf(FloatPredicate::Olt, n, x[1]);
                        let pick = b.select(lt, s, x[0]);
                        let wide = b.extsi(pick, i64);
                        let fl = b.sitofp(wide, f64);
                        b.truncf(fl, f32);
                        b.index_cast(wide, index);
                        wide
                    });
            },
        );
    }

    #[test]
    fn branches_with_block_arguments() {
        same_as(
            "func.func @abs(%x: i32) -> i32 {\n %0 = arith.constant 0 : i32\n %1 = arith.cmpi slt, %x, %0 : i32\n cf.cond_br %1, ^bb1, ^bb2(%x : i32)\n^bb1:\n %3 = arith.subi %0, %x : i32\n cf.br ^bb2(%3 : i32)\n^bb2(%2: i32):\n func.return %2 : i32\n}",
            |b| {
                let i32 = b.i32();
                b.func("abs").arg("x", i32).returns(&[i32]).define(|b, a| {
                    let zero = b.const_int(i32, 0);
                    let neg = b.cmpi(IntPredicate::Slt, a[0], zero);
                    let (flip, done) = (b.block(&[]), b.block(&[i32]));
                    b.cond_br(neg, (flip, &[]), (done, &[a[0]]));
                    b.at(flip);
                    let negated = b.subi(zero, a[0]);
                    b.br(done, &[negated]);
                    b.at(done);
                    let result = b.block_arg(done, 0);
                    b.ret(&[result]);
                });
            },
        );
    }

    #[test]
    fn switch() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("s").arg("x", i32).returns(&[i32]).define(|b, a| {
            let (d, one, two) = (b.block(&[]), b.block(&[]), b.block(&[]));
            b.switch(a[0], (d, &[]), &[(1, one, &[]), (2, two, &[])]);
            for (blk, v) in [(d, 0), (one, 10), (two, 20)] {
                b.at(blk);
                let c = b.const_int(i32, v);
                b.ret(&[c]);
            }
        });
        let t = text(b);
        assert!(
            t.contains("cf.switch %x : i32, [default: ^bb1, 1: ^bb2, 2: ^bb3]"),
            "{t}"
        );
    }

    #[test]
    fn structured_for() {
        same_as(
            "func.func @s(%n: index, %c: i1) -> i64 {\n %0 = arith.constant 0 : index\n %1 = arith.constant 1 : index\n %2 = arith.constant 0 : i64\n %3 = scf.for %4 = %0 to %n step %1 iter_args(%5 = %2) -> (i64) {\n %6 = arith.index_cast %4 : index to i64\n %7 = arith.addi %5, %6 : i64\n scf.yield %7 : i64\n }\n func.return %3 : i64\n}",
            |b| {
                let (index, i64, i1) = (b.index(), b.i64(), b.i1());
                b.func("s")
                    .arg("n", index)
                    .arg("c", i1)
                    .returns(&[i64])
                    .define(|b, a| {
                        let (zero, one) = (b.const_index(0), b.const_index(1));
                        let init = b.const_int(i64, 0);
                        let total = b.for_loop(zero, a[0], one, &[init], |b, i, carried| {
                            let i = b.index_cast(i, i64);
                            b.addi(carried[0], i)
                        });
                        total[0]
                    });
            },
        );
    }

    #[test]
    fn while_loops() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f")
            .arg("a", i32)
            .arg("n", i32)
            .returns(&[i32])
            .define(|b, a| {
                let (n, init) = (a[1], a[0]);
                let r = b.while_loop(
                    &[init],
                    &[i32],
                    |b, x| {
                        let go = b.cmpi(IntPredicate::Slt, x[0], n);
                        (go, x[0])
                    },
                    |b, y| b.addi(y[0], y[0]),
                );
                r[0]
            });
        let t = text(b);
        assert!(t.contains("scf.while (%"), "{t}");
        assert!(t.contains("} do {"), "{t}");
        assert!(t.contains("scf.condition("), "{t}");
    }

    #[test]
    fn while_without_values() {
        let mut b = Builder::new();
        let i1 = b.i1();
        b.func("f").arg("c", i1).define(|b, a| {
            b.while_loop(&[], &[], |_, _| (a[0], ()), |_, _| ());
        });
        let t = text(b);
        assert!(t.contains("scf.while () : () -> ()"), "{t}");
    }

    #[test]
    fn while_mismatches_are_errors() {
        let mut b = Builder::new();
        let (i32, f32, i1) = (b.i32(), b.f32(), b.i1());
        b.func("f")
            .arg("a", i32)
            .arg("f", f32)
            .arg("c", i1)
            .define(|b, a| {
                b.while_loop(&[a[0]], &[i32], |_, _| (a[2], a[1]), |_, y| y[0]);
            });
        assert!(failure(b).mentions("forwarded is f32"));
    }

    #[test]
    fn affine_apply_and_for() {
        let mut b = Builder::new();
        let index = b.index();
        b.func("f").arg("n", index).define(|b, a| {
            let map = b.affine_map(1, 1, |e| {
                let (d, s, two) = (e.d(0), e.s(0), e.c(2));
                let twice = e.mul(d, two);
                vec![e.add(twice, s)]
            });
            b.affine_for(0, 10, 2, |b, i| {
                b.affine_apply(map, &[i], &[a[0]]);
            });
            b.affine_for(a[0], 8, 1, |_, _| ());
        });
        let t = text(b);
        assert!(t.contains("affine.for %"), "{t}");
        assert!(t.contains("= 0 to 10 step 2"), "{t}");
        assert!(t.contains("affine.apply #affine.map<"), "{t}");
        let parsed = round_trip(
            "func.func @f(%n: index) {\n affine.for %i = 0 to 10 step 2 {\n %0 = affine.apply #affine.map<(d0)[s0] -> (d0 * 2 + s0)>(%i)[%n]\n }\n affine.for %j = %n to 8 {\n }\n}",
        );
        assert!(parsed.contains("affine.for"), "{parsed}");
    }

    /// `affine.if` with a value in each region: built, printed with its set, and run on the VM inside an `affine.for`.
    #[test]
    fn affine_if_yields_a_value_per_region() {
        let mut b = Builder::new();
        let index = b.index();
        b.func("f").arg("n", index).returns(&[index]).define(|b, a| {
            let slot = b.memref::<i64>(&[], index);
            let total = b.alloca(slot, &[]);
            let zero = b.const_index(0);
            b.store(zero, total, &[]);
            // i >= 5: d0 - 5 >= 0
            let set = b.affine_set(1, 0, |e| {
                let (d, five) = (e.d(0), e.c(5));
                vec![(e.sub(d, five), false)]
            });
            b.affine_for(0, a[0], 1, |b, i| {
                let picked = b.affine_if(set, &[i], &[], &[index], |b| b.const_index(10), |b| b.const_index(1));
                let t = b.load(total, &[]);
                let next = b.addi(t, picked[0]);
                b.store(next, total, &[]);
            });
            b.load(total, &[])
        });
        let built = b.finish().expect("builds");
        let t = built.text();
        assert!(t.contains("affine.if #affine.set<") && t.contains("} else {"), "{t}");
        let vm = crate::vm::Vm::new();
        vm.add_built(&built).expect("loads");
        // 0..5 give 1 each, 5..8 give 10 each
        assert_eq!(vm.call("f", &[crate::vm::Value::Int(8)]).unwrap().int().unwrap(), 35);
    }

    #[test]
    fn affine_mistakes() {
        let mut b = Builder::new();
        let index = b.index();
        b.func("f").arg("n", index).define(|b, a| {
            let _ = b.affine_map(2, 0, |e| {
                let (x, y) = (e.d(0), e.d(1));
                vec![e.mul(x, y)]
            });
            let map = b.affine_map(1, 0, |e| vec![e.d(0)]);
            b.affine_apply(map, &[a[0], a[0]], &[]);
        });
        let e = failure(b);
        assert!(e.mentions("dimension"), "{e}");
    }

    #[test]
    fn asm_blocks() {
        use crate::builder::asm::*;
        let mut b = Builder::new();
        let i64 = b.i64();
        b.func("f")
            .arg("a", i64)
            .arg("b", i64)
            .returns(&[i64])
            .define(|b, a| {
                let block = AsmBlock::new("aarch64")
                    .input("x0", a[0])
                    .input("x1", a[1])
                    .output("x0", i64)
                    .clobbers(["x9", "nzcv"])
                    .volatile();
                let sum = b.asm_block(block, |asm| {
                    asm.inst("adds", ["x0", "x0", "x1"]);
                    asm.label("done");
                    asm.emit(
                        AsmInst::new("ldr")
                            .operand("x9")
                            .operand(AsmMemory::new().reg("x1").comma_imm(8).writeback()),
                    );
                    asm.directive_commas("word", [imm(1), imm(2)]);
                    asm.raw(&[0xd503201f]);
                });
                sum[0]
            });
        let t = text(b);
        let parsed = round_trip(
            "func.func @f(%a: i64, %b: i64) -> i64 {\n %0 = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) clobbers(x9, nzcv) volatile {\n adds x0, x0, x1\n done:\n ldr x9, [x1, #8]!\n .word 1, 2\n .inst 0xd503201f\n }\n func.return %0 : i64\n}",
        );
        assert!(t.contains("asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) clobbers(x9, nzcv) volatile {"), "{t}");
        assert!(t.contains("ldr x9, [x1, #8]!"), "{t}");
        assert!(t.contains(".word 1, 2"), "{t}");
        assert_eq!(t.lines().count(), parsed.lines().count(), "{t}\n{parsed}");
    }

    #[test]
    fn locations() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let here = b.loc_file("a.dil", 3, 7);
        let name = b.loc_name("sum");
        let both = b.loc_callsite(name, here);
        b.func("f").arg("x", i32).returns(&[i32]).define(|b, a| {
            let one = b.with_loc(here, |b| b.const_int(i32, 1));
            let sum = b.with_loc(both, |b| b.addi(a[0], one));
            let (zero, ten, step) = (b.const_index(0), b.const_index(10), b.const_index(1));
            b.with_loc(name, |b| {
                b.for_loop(zero, ten, step, &[], |_, _, _| ());
            });
            sum
        });
        let t = text(b);
        assert!(t.contains("loc(\"a.dil\":3:7)"), "{t}");
        assert!(t.contains("loc(callsite(\"sum\" at \"a.dil\":3:7))"), "{t}");
        // only the ops built under a location have one
        assert_eq!(t.matches("loc(").count(), 3, "{t}");
    }

    #[test]
    fn type_definitions() {
        let mut b = Builder::new();
        let (i32, f32, index) = (b.i32(), b.f32(), b.index());
        let mut d = b.type_def("pair");
        let t = d.generic("T", "type");
        let pair = d.define(|b, _| b.tuple(&[t, t]));
        let mut d = b.type_def("matrix");
        let (t, m, n) = (
            d.generic("T", "type"),
            d.const_generic("M", index),
            d.const_generic("N", index),
        );
        let matrix = d.define(|b, _| b.tensor(&[m, n], t));
        let ints = pair.apply(&mut b, &[i32.into()]);
        let m44 = matrix.apply(&mut b, &[f32.into(), 4u64.into(), 4u64.into()]);
        b.func("f").arg("p", ints).arg("m", m44).define(|_, _| ());
        let text = text(b);
        let parsed = round_trip(
            "type.def @pair = tuple<!gen.t<0>, !gen.t<0>>\ntype.def @matrix = tensor<#gen.v<1>x#gen.v<2>x!gen.t<0>>\nfunc.func @f(%p: @pair<i32>, %m: @matrix<f32, 4, 4>) {\n func.return\n}",
        );
        assert_eq!(text, parsed);
    }

    #[test]
    fn recursive_type_definitions() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let mut d = b.type_def("list");
        let t = d.generic("T", "type");
        let list = d.define(|b, me| {
            let rest = me.apply(b, &[t.into()]);
            b.tuple(&[t, rest])
        });
        let ints = list.apply(&mut b, &[i32.into()]);
        b.func("f").arg("l", ints).define(|_, _| ());
        let text = text(b);
        let parsed = round_trip(
            "type.def @list = tuple<!gen.t<0>, @list<!gen.t<0>>>\nfunc.func @f(%l: @list<i32>) {\n func.return\n}",
        );
        assert_eq!(text, parsed);
        assert!(text.contains("%l: @list<i32>"), "{text}");
    }

    #[test]
    fn type_definition_mistakes() {
        let mut b = Builder::new();
        let (i32, f32) = (b.i32(), b.f32());
        let mut d = b.type_def("num");
        let t = d.generic("T", "integer");
        let num = d.define(|b, _| b.tuple(&[t, t]));
        num.apply(&mut b, &[f32.into()]);
        num.apply(&mut b, &[i32.into(), i32.into()]);
        num.apply(&mut b, &[3u64.into()]);
        let e = failure(b);
        assert!(e.mentions("does not satisfy"), "{e}");
        assert!(e.mentions("1 parameter(s), 2 given"), "{e}");
        assert!(e.mentions("needs a type"), "{e}");
    }

    #[test]
    fn integers_of_any_width() {
        let mut b = Builder::new();
        let i256 = b.i(256);
        let i8 = b.i8();
        let big = IntValue::parse("0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF").unwrap();
        b.func("f").returns(&[i256]).define(|b, _| {
            b.const_int(i8, 255);
            b.const_int(i8, -128);
            b.const_int(i256, big.clone())
        });
        let t = text(b);
        assert!(t.contains(&format!("{big} : i256")), "{t}");
        assert!(t.contains("255 : i8") && t.contains("-128 : i8"), "{t}");
    }

    #[test]
    fn wide_constants_must_fit() {
        let mut b = Builder::new();
        let (i8, i200) = (b.i8(), b.i(200));
        b.func("f").define(|b, _| {
            b.const_int(i8, 256);
            b.const_int(i8, -129);
            b.const_int(
                i200,
                IntValue::parse(
                    "0x1_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000",
                )
                .unwrap(),
            );
        });
        let e = failure(b);
        assert!(e.mentions("256 does not fit in i8"), "{e}");
        assert!(e.mentions("-129 does not fit in i8"), "{e}");
        assert!(e.mentions("does not fit in i200"), "{e}");
    }

    #[test]
    fn integer_text_is_parsed() {
        assert_eq!(IntValue::parse("-0b101").unwrap(), IntValue::from(-5));
        assert_eq!(IntValue::parse("1_000").unwrap(), IntValue::from(1000));
        assert!(IntValue::parse("12x").is_err());
    }

    #[test]
    fn memory() {
        same_as(
            "func.func @m(%n: index) {\n %0 = memref.alloc(%n) : memref<?xf32>\n %1 = arith.constant 0 : index\n %2 = memref.load %0[%1] : memref<?xf32>\n memref.store %2, %0[%1] : memref<?xf32>\n %3 = memref.dim %0, %1 : memref<?xf32>\n %4 = memref.cast %0 : memref<?xf32> to memref<?xf32>\n memref.copy %0, %4 : memref<?xf32> to memref<?xf32>\n memref.dealloc %0 : memref<?xf32>\n func.return\n}",
            |b| {
                let (f32, index) = (b.f32(), b.index());
                let buf = b.memref(&[-1], f32);
                b.func("m").arg("n", index).define(|b, a| {
                    let m = b.alloc(buf, &[a[0]]);
                    let i = b.const_index(0);
                    let v = b.load(m, &[i]);
                    b.store(v, m, &[i]);
                    b.dim(m, i);
                    let c = b.memref_cast(m, buf);
                    b.copy(m, c);
                    b.dealloc(m);
                });
            },
        );
    }

    #[test]
    fn tensors() {
        same_as(
            "func.func @t(%t: tensor<4xf32>, %v: f32) -> tensor<4xf32> {\n %0 = arith.constant 0 : index\n %1 = tensor.extract %t[%0] : tensor<4xf32>\n %2 = tensor.insert %v into %t[%0] : tensor<4xf32>\n %3 = tensor.splat %v : tensor<4xf32>\n %4 = tensor.dim %t, %0 : tensor<4xf32>\n %5 = tensor.empty() : tensor<2xf32>\n %6 = tensor.from_elements %v, %v : tensor<2xf32>\n func.return %2 : tensor<4xf32>\n}",
            |b| {
                let f32 = b.f32();
                let (t4, t2) = (b.tensor(&[4], f32), b.tensor(&[2], f32));
                b.func("t")
                    .arg("t", t4)
                    .arg("v", f32)
                    .returns(&[t4])
                    .define(|b, a| {
                        let i = b.const_index(0);
                        b.extract(a[0], &[i]);
                        let ins = b.insert(a[1], a[0], &[i]);
                        b.splat(a[1], t4);
                        b.tensor_dim(a[0], i);
                        b.empty(t2, &[]);
                        b.from_elements(&[a[1], a[1]], t2);
                        ins
                    });
            },
        );
    }

    #[test]
    fn structs() {
        same_as(
            "func.func @s(%p: struct<x: f32, y: f32>) -> f32 {\n %0 = struct.extract %p, x : struct<x: f32, y: f32>\n %1 = struct.make %0, %0 : struct<x: f32, y: f32>\n %2 = struct.insert %0 into %1, y : struct<x: f32, y: f32>\n func.return %0 : f32\n}",
            |b| {
                let f32 = b.f32();
                let point = b.struct_type(&[("x", f32), ("y", f32)]);
                b.func("s").arg("p", point).returns(&[f32]).define(|b, a| {
                    let x = b.struct_extract(a[0], "x");
                    let m = b.struct_make(point, &[x, x]);
                    b.struct_insert(x, m, "y");
                    x
                });
            },
        );
    }

    #[test]
    fn names() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").arg("x", i32).define(|b, a| {
            b.named("twice").addi(a[0], a[0]);
            b.named("twice").addi(a[0], a[0]);
            b.addi(a[0], a[0]);
        });
        let t = text(b);
        assert!(
            t.contains("%twice = ") && t.contains("%twice_1 = ") && t.contains("%0 = "),
            "{t}"
        );
    }

    #[test]
    fn a_dialect_op_without_a_trait() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").define(|b, _| {
            let v = b
                .op("test.make")
                .result(i32)
                .attr("tag", Attr::str("x"))
                .build()
                .one();
            b.op("test.use").operand(v).build();
        });
        let t = text(b);
        assert!(
            t.contains("\"test.make\"() {tag = \"x\"} : () -> i32") || t.contains("test.make"),
            "{t}"
        );
    }
}

mod mistakes {
    use super::*;

    #[test]
    fn operands_of_different_types() {
        let mut b = Builder::new();
        let (i32, i64) = (b.i32(), b.i64());
        b.func("f").arg("a", i32).arg("b", i64).define(|b, a| {
            b.addi(a[0], a[1]);
        });
        let e = failure(b);
        assert!(e.mentions("different types"), "{e}");
        assert_eq!(e.len(), 1, "{e}");
        assert!(
            e.iter()
                .next()
                .unwrap()
                .at
                .file()
                .ends_with("builder_api.rs"),
            "{e}"
        );
    }

    #[test]
    fn one_mistake_is_one_error() {
        // everything built from the bad value is skipped
        let mut b = Builder::new();
        let (i32, f32) = (b.i32(), b.f32());
        b.func("f")
            .arg("a", i32)
            .arg("x", f32)
            .returns(&[i32])
            .define(|b, a| {
                let bad = b.addi(a[0], a[1]);
                let more = b.muli(bad, bad);
                let again = b.subi(more, bad);
                again
            });
        assert_eq!(failure(b).len(), 1);
    }

    #[test]
    fn building_after_a_terminator() {
        let mut b = Builder::new();
        let i32 = b.i32();
        b.func("f").define(|b, _| {
            b.ret(&[]);
            b.const_int(i32, 1);
        });
        assert!(failure(b).mentions("already ends in a terminator"));
    }

    #[test]
    fn the_wrong_return() {
        let mut b = Builder::new();
        let (i32, f32) = (b.i32(), b.f32());
        b.func("f")
            .returns(&[i32])
            .define(|b, _| b.const_float(f32, 1.0));
        assert!(failure(b).mentions("returns i32"));
    }

    #[test]
    fn a_call_with_the_wrong_arguments() {
        let mut b = Builder::new();
        let (i32, f32) = (b.i32(), b.f32());
        let callee = b.func("g").arg("x", i32).returns(&[i32]).declare();
        b.func("f").arg("y", f32).define(|b, a| {
            b.call(&callee, &[a[0]]);
            b.call(&callee, &[]);
        });
        let e = failure(b);
        assert!(
            e.mentions("expected i32, found f32") && e.mentions("takes 1 argument"),
            "{e}"
        );
    }

    #[test]
    fn a_generic_that_cannot_be_inferred() {
        let mut b = Builder::new();
        let i32 = b.i32();
        let make = {
            let mut f = b.func("make");
            let t = f.generic("T", "type");
            f.returns(&[t]);
            f.declare()
        };
        b.func("f").define(|b, _| {
            b.call(&make, &[]);
            let _ = i32;
        });
        assert!(failure(b).mentions("cannot infer"));
    }

    #[test]
    fn a_branch_with_the_wrong_arguments() {
        let mut b = Builder::new();
        let (i32, f32) = (b.i32(), b.f32());
        b.func("f").arg("x", f32).define(|b, a| {
            let target = b.block(&[i32]);
            b.br(target, &[a[0]]);
            b.br(target, &[]);
            b.at(target);
            b.ret(&[]);
        });
        let e = failure(b);
        assert!(
            e.mentions("is f32, it takes i32") && e.mentions("takes 1 argument"),
            "{e}"
        );
    }

    #[test]
    fn a_value_from_an_enclosing_region_is_fine() {
        let mut b = Builder::new();
        let (i32, i1) = (b.i32(), b.i1());
        b.func("f").arg("c", i1).define(|b, _| {
            let outer = b.const_int(i32, 1);
            let (zero, one) = (b.const_index(0), b.const_index(1));
            b.for_loop(zero, one, one, &[], |b, _, _| {
                b.addi(outer, outer);
            });
        });
        text(b);
    }

    #[test]
    fn a_yield_that_does_not_match_its_op() {
        let mut b = Builder::new();
        let (i32, f32) = (b.i32(), b.f32());
        b.func("f").arg("n", i32).define(|b, a| {
            let (zero, one) = (b.const_index(0), b.const_index(1));
            b.for_loop(zero, one, one, &[a[0]], |b, _, _| b.const_float(f32, 1.0));
        });
        assert!(failure(b).mentions("op produces i32"));
    }

    #[test]
    fn indices_of_the_wrong_kind() {
        let mut b = Builder::new();
        let (f32, i32) = (b.f32(), b.i32());
        let t = b.tensor(&[4, 4], f32);
        b.func("f").arg("t", t).arg("i", i32).define(|b, a| {
            b.extract(a[0], &[a[1]]);
        });
        let e = failure(b);
        assert!(e.mentions("2 index value(s)"), "{e}");
    }

    #[test]
    fn strict_mode_panics_at_the_mistake() {
        let result = std::panic::catch_unwind(|| {
            let mut b = Builder::new();
            b.strict(true);
            let (i32, i64) = (b.i32(), b.i64());
            b.func("f").arg("a", i32).arg("b", i64).define(|b, a| {
                b.addi(a[0], a[1]);
            });
        });
        assert!(result.is_err());
    }

    #[test]
    fn errors_name_the_op_and_the_call_site() {
        let mut b = Builder::new();
        let (i32, f32) = (b.i32(), b.f32());
        b.func("f").arg("a", i32).arg("b", f32).define(|b, a| {
            b.addi(a[0], a[1]);
        });
        let e = failure(b);
        let first = e.iter().next().unwrap();
        assert_eq!(first.op.as_deref(), Some("arith.addi"));
        assert!(first.to_string().contains("builder_api.rs:"), "{first}");
    }
}

mod more_ops {
    use super::*;

    #[test]
    fn region_ops_of_scf_are_built_and_read_back() {
        let mut b = Builder::new();
        let (i32, index) = (b.i32(), b.index());
        b.func("f")
            .arg("x", i32)
            .arg("i", index)
            .arg("n", index)
            .returns(&[i32])
            .define(|b, a| {
                let x = a[0];
                let once = b.execute_region(&[i32], |b| b.addi(x, x));
                let chosen = b.index_switch(
                    a[1],
                    &[i32],
                    vec![(
                        2,
                        Box::new(move |_: &mut Builder| Values::from_iter([once[0]]))
                            as CaseBody<'_>,
                    )],
                    |b| b.addi(x, x),
                );
                b.forall(&[a[2]], |_, _| {});
                let (c0, c1) = (b.const_index(0), b.const_index(1));
                b.parallel(&[c0], &[a[2]], &[c1], |_, _| {});
                chosen[0]
            });
        let t = text(b);
        assert!(
            t.contains("scf.execute_region")
                && t.contains("scf.index_switch")
                && t.contains("scf.forall")
                && t.contains("scf.parallel"),
            "{t}"
        );
    }

    #[test]
    fn the_new_memref_ops_are_built_and_read_back() {
        let mut b = Builder::new();
        let f32 = b.f32();
        let flat = b.memref(&[Dim::Fixed(6), Dim::Fixed(4)], f32);
        let cube = b.memref(&[Dim::Fixed(2), Dim::Fixed(3), Dim::Fixed(4)], f32);
        let dynamic = b.memref(&[Dim::Dynamic], f32);
        let index = b.index();
        b.func("f")
            .arg("c", cube)
            .arg("m", dynamic)
            .arg("n", index)
            .arg("v", f32)
            .returns(&[index])
            .define(|b, a| {
                let r = b.rank(a[1]);
                let _flat = b.collapse_shape(a[0], &[&[0, 1], &[2]], flat);
                let _old = b.atomic_rmw("addf", a[3], a[1], &[r]);
                let _big = b.realloc(a[1], Some(a[2]), dynamic);
                r
            });
        let t = text(b);
        assert!(
            t.contains("memref.rank %m")
                && t.contains("memref.collapse_shape %c [[0, 1], [2]]")
                && t.contains("memref.atomic_rmw addf")
                && t.contains("memref.realloc %m(%n)"),
            "{t}"
        );
    }
}

/// An IR section of another file (a front end's `#ir` snippet), converted into a built function: its `%a` and `%b` are the
/// function's arguments and its `T` a type the builder gives; its ops say where they are in that file.
mod sections {
    use std::sync::Arc;

    use dark_lang_common::index::Index;
    use dark_lang_common::lexer::source_manager::SourceManager;
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use super::*;
    use crate::lexer::Tok;
    use crate::parser::convert::Section;
    use crate::parser::cst::parse_region_cst;
    use crate::parser::ir::source::SourceRegistry;

    #[test]
    fn a_section_runs_with_the_values_and_types_it_is_given() {
        let ctx = Arc::new(crate::parser::ir::context::Context::new());
        let mut b = Builder::with_context(ctx.clone());
        let store = ctx.value_store().clone();
        let text = "front end code #ir {\n  %r = arith.addi %a, %b : T\n  scf.yield %r : T\n}\n";
        let strings = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = strings.clone();
        let buf = Arc::new(crate::lexer::lex::lex(
            store.clone(),
            Arc::new(SourceManager::from_string("snippet.dk", text.to_owned())),
            consumer.clone(),
            dark_lang_diagnostics::code_registry(),
        ));
        let open = (0..buf.size())
            .map(|i| dark_lang_common::lexer::token_buffer::TokenIndex::new(i as i32))
            .find(|&t| buf.get_kind(t) == Tok::LBrace)
            .expect("a `{`");
        let alloc = dark_lang_adt::sync_bump::SyncBump::new();
        let cst = parse_region_cst(ctx.clone(), &buf, open, &consumer, dark_lang_diagnostics::code_registry(), &alloc);
        assert!(!cst.has_error);
        let source = ctx.extension::<SourceRegistry>().add(buf.clone());

        let i64 = b.i64();
        let (a, bb) = (store.identifiers().intern("a"), store.identifiers().intern("b"));
        b.func("add").arg("a", i64).arg("b", i64).returns(&[i64]).define(|b, args| {
            let section = Section { buf: buf.clone(), cst: &cst.cst, source };
            let out = b.ir_section(
                section,
                &[(a, args[0]), (bb, args[1])],
                &[("T", i64)],
                &[],
                &[i64],
                &consumer,
                dark_lang_diagnostics::code_registry(),
            );
            out.unwrap_or_else(|| panic!("converts:\n{}", strings.take()))[0]
        });
        let built = b.finish().unwrap_or_else(|e| panic!("{e}"));
        let printed = built.text();
        assert!(printed.contains("scf.execute_region") && printed.contains("arith.addi %a, %b : i64"), "{printed}");
        // the section's ops are located in the file they were written in
        let module = &built.module;
        let located = module
            .block_ops(module.module_block())
            .flat_map(|f| crate::parser::ir::walk::ops_under(module, f))
            .filter(|&op| module.get_string(module.op(op).name) == "arith.addi")
            .all(|op| module.op(op).loc.is_valid());
        assert!(located, "{printed}");

        let vm = crate::vm::Vm::new();
        vm.set_leak_report(false);
        vm.add_built(&built).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(vm.call("add", &[crate::vm::Value::Int(40), crate::vm::Value::Int(2)]), Ok(crate::vm::Value::Int(42)));
    }
}
