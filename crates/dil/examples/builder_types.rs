//! Types: structs and unions, `type.def` (generic and recursive), integers of any width.
//!
//! cargo run -p dark-lang-dil --example builder_types

use dark_lang_dil::builder::prelude::*;

fn main() {
    let mut b = Builder::new();
    let (i32, f32, i256) = (b.i32(), b.f32(), b.i(256));

    // struct and union types are structural
    let point = b.struct_type(&[("x", f32), ("y", f32)]);
    b.func("flip")
        .arg("p", point)
        .returns(&[point])
        .define(|b, a| {
            let (x, y) = (b.struct_extract(a[0], "x"), b.struct_extract(a[0], "y"));
            b.struct_make(point, &[y, x])
        });

    // type.def @pair = tuple<!gen.t<0>, !gen.t<0>>
    let mut d = b.type_def("pair");
    let t = d.generic("T", "type");
    let pair = d.define(|b, _| b.tuple(&[t, t]));
    let pair_of_ints = pair.apply(&mut b, &[i32.into()]);

    // type.def @list = tuple<!gen.t<0>, @list<!gen.t<0>>>: applying itself makes it recursive
    let mut d = b.type_def("list");
    let t = d.generic("T", "type");
    let list = d.define(|b, me| {
        let rest = me.apply(b, &[t.into()]);
        b.tuple(&[t, rest])
    });
    let list_of_ints = list.apply(&mut b, &[i32.into()]);

    b.func("use")
        .arg("p", pair_of_ints)
        .arg("l", list_of_ints)
        .define(|_, _| ());

    // integers wider than i128
    let all_ones =
        IntValue::parse("0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF").expect("a number");
    b.func("wide")
        .returns(&[i256])
        .define(|b, _| b.const_int(i256, all_ones.clone()));

    println!("{}", b.finish().expect("the module is well formed").text());
}
