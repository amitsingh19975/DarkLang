/// Layer 2: Round-trip tests — parse → dump → re-parse → dump → assert equal.
/// No expected strings: the IR is its own spec.
use dark_lang_dil::testing::round_trip;


#[test]
fn round_trip_arith_constants() {
    // Module-level ops produce synthetic `<module_body>`/`<entry>` names that
    // don't re-parse — wrap in an explicit function for round-trip testing.
    round_trip(
        r#"
        func.def @consts() {
            ^entry:
                %c0 = arith.const 0 : !i32;
                %c1 = arith.const 1 : !i32;
                %pi = arith.const 3.14 : !f64;
                %ok = arith.const true;
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_func_add() {
    round_trip(
        r#"
        func.def @add(%a : !i32, %b : !i32) -> !i32 {
            ^entry:
                %res = arith.addi %a, %b : !i32;
                ctrl.ret %res : !i32;
        }
        "#,
    );
}

#[test]
fn round_trip_affine_aliases() {
    round_trip(
        r#"
        #id   = #affine.map(d0, d1; s0, s1) -> d0 * s0 + d1 * s1;
        #row  = #affine.map(d0, d1) -> d0;
        #col  = #affine.map(d0, d1) -> d1;
        #sym  = #affine.map(; s0) -> s0 + 1;
        "#,
    );
}

#[test]
fn round_trip_memref_named_attrs() {
    round_trip(
        r#"
        #layout = #affine.map(d0, d1; s0, s1) -> d0 * s0 + d1 * s1;
        func.def @f(%A : !mem.ref<!i32, ?, ?, layout = #layout, space = 1>) {
            ^entry:
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_string_alias() {
    round_trip(r#"#msg = "hello";"#);
}

#[test]
fn round_trip_multiple_funcs() {
    round_trip(
        r#"
        func.def @add(%a : !i32, %b : !i32) -> !i32 {
            ^entry:
                %r = arith.addi %a, %b : !i32;
                ctrl.ret %r : !i32;
        }
        func.def @mul(%a : !i32, %b : !i32) -> !i32 {
            ^entry:
                %r = arith.muli %a, %b : !i32;
                ctrl.ret %r : !i32;
        }
        "#,
    );
}

#[test]
fn round_trip_func_closure_no_capture() {
    round_trip(
        r#"
        func.def @make_adder() {
            ^entry:
                %f = func.closure (%x: !i32, %y: !i32) -> !i32 {
                    ^entry:
                        %r = arith.addi %x, %y : !i32;
                        ctrl.ret %r : !i32;
                };
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_func_closure_unit_return() {
    round_trip(
        r#"
        func.def @f() {
            ^entry:
                %g = func.closure (%x: !i32) {
                    ^entry:
                        ctrl.ret;
                };
                ctrl.ret;
        }
        "#,
    );
}
