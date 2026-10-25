//! Round-trip coverage for structured builtin types — shaped types carry
//! `Fixed`/`?` (Dynamic) extents (MLIR route: symbolic sizes live on ops, not
//! the type). Types ride on function params/returns.

use dark_lang_dil::testing::round_trip;

fn param_ty(ty: &str) {
    round_trip(&format!(
        "func.def @f(%a: {ty}) -> !i32 {{ ^e: ctrl.ret %x : !i32 }}"
    ));
}

#[test]
fn array() {
    param_ty("!array<!i32, 16>");
    param_ty("!array<!i32, ?>");
}

#[test]
fn vector() {
    param_ty("!vec<!f32, 4>");
}

#[test]
fn memref() {
    param_ty("!memref<!f32, 4, 8>");
    param_ty("!memref<!f32, ?, 8, ?>");
    param_ty("!memref<!f32, ?>");
}

#[test]
fn tensor() {
    param_ty("!tensor<!f64, 2, 3, 4>");
    param_ty("!tensor<!f64, ?, ?>");
}

#[test]
fn nested_element_type() {
    param_ty("!memref<!array<!i32, 4>, ?>");
    param_ty("!tensor<!vec<!f32, 4>, 8>");
}
