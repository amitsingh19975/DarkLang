//! Building a module with the procedural builder: functions, control flow, calls, errors.
//!
//! cargo run -p dark-lang-dil --example builder_basics

use dark_lang_dil::builder::prelude::*;

fn main() {
    let mut b = Builder::new();
    let (i64, index) = (b.i64(), b.index());

    // func.func @square(%x: i64) -> i64
    let square = b
        .func("square")
        .arg("x", i64)
        .returns(&[i64])
        .define(|b, a| b.muli(a[0], a[0]));

    // sum of squares below n, with a loop that carries the total and a call in the body
    b.func("sum_squares")
        .arg("n", index)
        .returns(&[i64])
        .define(|b, a| {
            let (zero, one) = (b.const_index(0), b.const_index(1));
            let init = b.const_int(i64, 0);
            let total = b.for_loop(zero, a[0], one, &[init], |b, i, carried| {
                let i = b.index_cast(i, i64);
                let sq = b.call(&square, &[i]).one();
                b.addi(carried[0], sq)
            });
            total[0]
        });

    // branches with block arguments
    b.func("abs").arg("x", i64).returns(&[i64]).define(|b, a| {
        let zero = b.const_int(i64, 0);
        let negative = b.cmpi(IntPredicate::Slt, a[0], zero);
        let (neg, pos, join) = (b.block(&[]), b.block(&[]), b.block(&[i64]));
        b.cond_br(negative, (neg, &[]), (pos, &[]));
        b.at(neg);
        let flipped = b.subi(zero, a[0]);
        b.br(join, &[flipped]);
        b.at(pos);
        b.br(join, &[a[0]]);
        b.at(join);
        let r = b.block_arg(join, 0);
        b.ret(&[r]);
    });

    println!("{}", b.finish().expect("the module is well formed").text());

    // mistakes are collected, each with the line that made it
    let mut b = Builder::new();
    let (i32, f32) = (b.i32(), b.f32());
    b.func("oops").arg("a", i32).arg("b", f32).define(|b, a| {
        b.addi(a[0], a[1]);
    });
    if let Err(errors) = b.finish() {
        println!("// the builder reports:\n{errors}");
    }
}
