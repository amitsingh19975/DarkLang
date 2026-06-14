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
        func.def @f(%A : !memref(!i32, ?, ?, layout = #layout, space = 1)) {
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

#[test]
fn round_trip_generic_struct() {
    round_trip(
        r#"
        !Pair(%T: !type, %U: !type) = struct.def {
            first: %T,
            second: %U,
        }
        !Node(%T: !type) = struct.def {
            value: %T,
            next: !ptr(!Node(%T)),
        }
        func.def @f(%p: !Pair(!i32, !f32)) -> !i32 {
            ^entry:
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_consteval_type_param() {
    // `#const %T: !type` = consteval type param; bare `%rt: !type` = constexpr
    // (runtime-capable) type value. Both round-trip.
    round_trip(
        r#"
        func.def @id(#const %T: !type, %x: %T, %rt: !type) -> %T {
            ^entry:
                ctrl.ret %x;
        }
        "#,
    );
}

#[test]
fn round_trip_aggregate_def_attrs() {
    // Attr dict on the aggregate def header (layout/repr metadata).
    round_trip(
        r#"
        !S = union.def #{ repr = "C" } {
            i: !i32,
            f: !f32,
        }
        !P(%T: !type) = struct.def #{ packed = true } {
            a: %T,
        }
        "#,
    );
}

#[test]
fn round_trip_recursive_ptr_alias() {
    // Recursive plain alias guarded by `!ptr` is legal — kept nominal (not
    // inlined), references stay `!Node`.
    round_trip(
        r#"
        !Node = !tuple(!i32, !ptr(!Node));
        func.def @f(%n: !Node) -> !i32 {
            ^entry:
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_struct_accessors() {
    // struct dialect: extract / insert / build over a nominal struct.
    round_trip(
        r#"
        !Point = struct.def {
            x: !i32,
            y: !i32,
        }
        func.def @go(%p: !Point, %v: !i32) -> !i32 {
            ^entry:
                %x = struct.extract %p #{ field = "x" } : !Point -> !i32;
                %p2 = struct.insert %p, %v #{ field = "y" } : !Point -> !Point;
                %z = struct.build %x, %v : (!i32, !i32) -> !Point;
                ctrl.ret %x;
        }
        "#,
    );
}

#[test]
fn round_trip_union_def_and_ops() {
    // Untagged union type + the union dialect's reinterpret ops.
    round_trip(
        r#"
        !Scalar = union.def {
            i: !i32,
            f: !f32,
        }
        !Boxed(%T: !type) = union.def {
            val: %T,
            raw: !ptr(!i8),
        }
        func.def @use(%s: !Scalar) -> !i32 {
            ^entry:
                %v = union.extract %s : !Scalar -> !i32;
                %u = union.build %v : !i32 -> !Scalar;
                %c = union.cast %u : !Scalar -> !f32;
                ctrl.ret %v;
        }
        "#,
    );
}

#[test]
fn round_trip_const_generic_dims() {
    // `#const %N: !i32` const value param, used as array/vec/tensor dims.
    round_trip(
        r#"
        func.def @mk(#const %N: !i32, %x: !f32) -> !array(!f32, %N) {
            ^entry:
                ctrl.ret;
        }
        func.def @vm(#const %N: !i32) -> !tensor(!f32, %N, 4, %N) {
            ^entry:
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_ctrl_yield() {
    // `ctrl.yield` — region-result terminator (single + multi value).
    round_trip(
        r#"
        func.def @one() -> !i32 {
            ^entry:
                %a = arith.const 10 : !i32;
                ctrl.yield %a : !i32;
        }
        func.def @many() {
            ^entry:
                %a = arith.const 10 : !i32;
                %b = arith.const 20 : !i32;
                ctrl.yield %a, %b;
        }
        "#,
    );
}

#[test]
fn round_trip_parameterized_alias() {
    round_trip(
        r#"
        !PairT(%A: !type, %B: !type) = !tuple(%A, %B);
        !Boxed(%T: !type) = !ptr(%T);
        func.def @g(%x: !PairT(!i32, !f32), %y: !Boxed(!i64)) -> !i32 {
            ^entry:
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_nested_module() {
    // Nested `module @name { ... }` is a real op with its own symbol table.
    round_trip(
        r#"
        module @inner {
            func.def @bar() {
                ^entry:
                    ctrl.ret;
            }
        }
        func.def @foo() {
            ^entry:
                ctrl.ret;
        }
        "#,
    );
}

#[test]
fn round_trip_func_call_forms() {
    // `func.call` accepts paren and comma arg forms; the dumper emits comma
    // form, so this also pins round-trip stability.
    round_trip(
        r#"
        func.def @add(%a : !i32, %b : !i32) -> !i32 {
            ^entry:
                %p = func.call @add(%a, %b) : (!i32, !i32) -> !i32;
                %c = func.call @add, %a, %b : (!i32, !i32) -> !i32;
                ctrl.ret %a : !i32;
        }
        "#,
    );
}

#[test]
fn round_trip_any_type() {
    round_trip(
        r#"
        func.def @dyn(%x : !any) -> !any {
            ^entry:
                ctrl.ret %x : !any;
        }
        "#,
    );
}

#[test]
fn round_trip_variadic() {
    round_trip(
        r#"
        func.def @printf(%fmt : !ptr(!i8), ...) -> !i32 {
            ^entry:
                %z = arith.const 0 : !i32;
                ctrl.ret %z : !i32;
        }
        "#,
    );
}

#[test]
fn round_trip_closure_with_return() {
    round_trip(
        r#"
        func.def @make() {
            ^entry:
                %f = func.closure (%x : !i32, %y : !i32) -> !i32 {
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
fn round_trip_graph_yield() {
    // `func.graph` result type inferred from `ctrl.yield`.
    round_trip(
        r#"
        func.def @g() -> !i32 {
            ^entry:
                %r = func.graph {
                    ^n1:
                        %a = arith.const 5 : !i32;
                        ctrl.yield %a : !i32;
                };
                ctrl.ret %r : !i32;
        }
        "#,
    );
}
