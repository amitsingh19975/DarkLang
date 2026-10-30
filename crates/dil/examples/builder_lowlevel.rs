//! Affine maps and loops, inline assembly, source locations and `scf.while`.
//!
//! cargo run -p dark-lang-dil --example builder_lowlevel

use dark_lang_dil::builder::{asm::*, prelude::*};

fn main() {
    let mut b = Builder::new();
    let (i32, i64, index) = (b.i32(), b.i64(), b.index());

    // affine: (d0)[s0] -> (d0 * 2 + s0), applied inside a loop
    b.func("strided").arg("base", index).define(|b, a| {
        let map = b.affine_map(1, 1, |e| {
            let (d, s, two) = (e.d(0), e.s(0), e.c(2));
            let twice = e.mul(d, two);
            vec![e.add(twice, s)]
        });
        b.affine_for(0, 16, 4, |b, i| {
            b.affine_apply(map, &[i], &[a[0]]);
        });
    });

    // scf.while: double until the limit
    b.func("grow")
        .arg("start", i32)
        .arg("limit", i32)
        .returns(&[i32])
        .define(|b, a| {
            let limit = a[1];
            let r = b.while_loop(
                &[a[0]],
                &[i32],
                |b, x| (b.cmpi(IntPredicate::Slt, x[0], limit), x[0]),
                |b, y| b.addi(y[0], y[0]),
            );
            r[0]
        });

    // inline assembly with an explicit register interface
    b.func("add_asm")
        .arg("a", i64)
        .arg("b", i64)
        .returns(&[i64])
        .define(|b, a| {
            let block = AsmBlock::new("aarch64")
                .input("x0", a[0])
                .input("x1", a[1])
                .output("x0", i64)
                .clobbers(["nzcv"])
                .volatile();
            let sum = b.asm_block(block, |asm| {
                asm.inst("adds", ["x0", "x0", "x1"]);
                asm.emit(
                    AsmInst::new("ldr")
                        .operand("x9")
                        .operand(AsmMemory::new().reg("x1").comma_imm(8)),
                );
            });
            sum[0]
        });

    // locations: every op built inside `with_loc` carries it
    let here = b.loc_file("example.dil", 3, 7);
    b.func("located")
        .arg("x", i32)
        .returns(&[i32])
        .define(|b, a| {
            let one = b.with_loc(here, |b| b.const_int(i32, 1));
            b.with_loc(here, |b| b.addi(a[0], one))
        });

    println!("{}", b.finish().expect("the module is well formed").text());
}
