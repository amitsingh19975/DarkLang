/// Layer 1: Snapshot tests — parse → IR dump compared against stored string.
///
/// Run `UPDATE_EXPECT=1 cargo test --test snapshot` to auto-update snapshots.
use dark_lang_dil::testing::compile_dump;
use expect_test::expect;

// == arith

#[test]
fn arith_constants() {
    let ir = compile_dump(
        r#"
        %c0    = arith.const 0 : !i32;
        %c1    = arith.const 1 : !i32;
        %c42   = arith.const 42 : !i64;
        %ftrue = arith.const true;
        %pi_f  = arith.const 3.14 : !f64;
        "#,
    );
    expect![[r#"
        func.def @"<module_body>"() {
          ^<entry>:
            %c0 = arith.const 0 : !i32
            %c1 = arith.const 1 : !i32
            %c42 = arith.const 42 : !i64
            %ftrue = arith.const true
            %pi_f = arith.const 3.14 : !f64
        }"#]]
    .assert_eq(ir.trim());
}

#[test]
fn arith_addi() {
    let ir = compile_dump(
        r#"
        func.def @add(%a : !i32, %b : !i32) -> !i32 {
            ^entry:
                %res = arith.addi %a, %b : !i32;
                ctrl.ret %res : !i32;
        }
        "#,
    );
    expect![[r#"
        func.def @add(%a : !i32, %b : !i32) -> !i32 {
          ^entry:
            %res = arith.addi %a, %b : !i32
            ctrl.ret %res : !i32
        }"#]]
    .assert_eq(ir.trim());
}

#[test]
fn arith_muli() {
    let ir = compile_dump(
        r#"
        func.def @mul(%a : !i32, %b : !i32) -> !i32 {
            ^entry:
                %res = arith.muli %a, %b : !i32;
                ctrl.ret %res : !i32;
        }
        "#,
    );
    expect![[r#"
        func.def @mul(%a : !i32, %b : !i32) -> !i32 {
          ^entry:
            %res = arith.muli %a, %b : !i32
            ctrl.ret %res : !i32
        }"#]]
    .assert_eq(ir.trim());
}

// == affine

#[test]
fn affine_map_aliases() {
    let ir = compile_dump(
        r#"
        #id_map  = #affine.map(d0, d1; s0, s1) -> d0 * s0 + d1 * s1;
        #row_map = #affine.map(d0, d1) -> d0;
        #col_map = #affine.map(d0, d1) -> d1;
        #sym_map = #affine.map(; s0) -> s0 + 1;
        "#,
    );
    expect![[r#"
        #id_map = #affine.map(d0, d1; s0, s1) -> d0 * s0 + d1 * s1;

        #row_map = #affine.map(d0, d1) -> d0;

        #col_map = #affine.map(d0, d1) -> d1;

        #sym_map = #affine.map(; s0) -> s0 + 1;"#]]
    .assert_eq(ir.trim());
}

#[test]
fn affine_apply_inline() {
    let ir = compile_dump(
        r#"
        func.def @f(%n : !i32, %stride : !i32) -> !i32 {
            ^entry:
                %r = affine.apply #affine.map(d0; s0) -> d0 * s0 (%n, %stride) : !i32;
                ctrl.ret %r : !i32;
        }
        "#,
    );
    expect![[r#"
        func.def @f(%n : !i32, %stride : !i32) -> !i32 {
          ^entry:
            %r = affine.apply #affine.map(d0; s0) -> d0 * s0, %n, %stride : !i32
            ctrl.ret %r : !i32
        }"#]]
    .assert_eq(ir.trim());
}

// == types

#[test]
fn memref_with_attrs() {
    let ir = compile_dump(
        r#"
        #layout = #affine.map(d0, d1; s0, s1) -> d0 * s0 + d1 * s1;
        func.def @f(%A : !mem.ref<!i32, ?, ?, layout = #layout, space = 1>) {
            ^entry:
                ctrl.ret;
        }
        "#,
    );
    expect![[r#"
        #layout = #affine.map(d0, d1; s0, s1) -> d0 * s0 + d1 * s1;

        func.def @f(%A : !mem.ref<!i32, ?, ?, layout = #layout, space = 1>) {
          ^entry:
            ctrl.ret
        }"#]]
    .assert_eq(ir.trim());
}

// == literals

#[test]
fn float_display() {
    let ir = compile_dump("%pi = arith.const 3.14 : !f64;");
    assert!(
        ir.contains("3.14"),
        "float should display as 3.14, got:\n{ir}"
    );
}

#[test]
fn string_alias() {
    let ir = compile_dump(r#"#msg = "hello";"#);
    expect![[r#"#msg = "hello";"#]].assert_eq(ir.trim());
}
