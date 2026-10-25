//! Round-trip coverage for every `func` op.

use dark_lang_dil::testing::round_trip;

#[test]
fn def() {
    // No return, void body.
    round_trip("func.def @f() { ^entry: ctrl.unreachable }");
    // Public + single return.
    round_trip("func.def public @f(%a: !i32) -> !i32 { ^entry: ctrl.ret %a : !i32 }");
    // Private visibility.
    round_trip("func.def private @f(%a: !i32) -> !i32 { ^entry: ctrl.ret %a : !i32 }");
    // Multiple returns.
    round_trip(
        "func.def @f(%a: !i32, %b: !i32) -> (!i32, !i32) { ^entry: ctrl.ret %a, %b : (!i32, !i32) }",
    );
    // Forward declaration (no body).
    round_trip("func.def @extern(%a: !i32) -> !i32;");
    // Const-eval — spelled as a `const` attribute, not a `#const` prefix.
    round_trip("func.def @c(%a: !i32) -> !i32 #{ const } { ^e: ctrl.ret %a : !i32 }");
    round_trip(
        "func.def @c(%a: !i32) -> !i32 #{ const, inline = true } { ^e: ctrl.ret %a : !i32 }",
    );
    // Comptime param — carried in the type (`!const(!T)`), not a `#const` prefix.
    round_trip("func.def @g(%n: !const(!i32), %a: !i32) -> !i32 { ^e: ctrl.ret %a : !i32 }");
    // Per-parameter attributes.
    round_trip(
        "func.def @h(%a: !i32 #{ noalias }, %b: !i32 #{ align = 8 }) -> !i32 { ^e: ctrl.ret %a : !i32 }",
    );
    // Type-level attribute (encoding) as a generic type argument — MLIR
    // `tensor<..., #encoding>`.
    round_trip("func.def @e(%a: !tensor<!f32, #{ sparse }>) -> !i32 { ^e: ctrl.ret %a : !i32 }");
}

#[test]
fn call() {
    round_trip("%r = func.call @callee(%a, %b) : (!i32, !i32) -> !i32");
    round_trip("%r = func.call @noargs() : () -> !i32");
}

#[test]
fn call_indirect() {
    round_trip("%r = func.call_indirect %f(%a) : (!i32) -> !i32");
}

#[test]
fn func_ref() {
    round_trip("%f = func.ref @foo : !fn");
}

#[test]
fn closure() {
    round_trip("%f = func.closure (%x: !i32) -> !i32 { ^entry: ctrl.ret %x : !i32 }");
    round_trip(
        "%f = func.closure (%x: !i32, %y: !i32) -> (!i32, !i32) { ^entry: ctrl.ret %x, %y : (!i32, !i32) }",
    );
}

#[test]
fn graph() {
    round_trip("%r = func.graph { ^n1: %x = arith.add %a, %b : !i32 }");
}

#[test]
fn nested_module() {
    round_trip("module @inner { func.def @g(%a: !i32) -> !i32 { ^e: ctrl.ret %a : !i32 } }");
}
