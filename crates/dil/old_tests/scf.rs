//! Round-trip coverage for the `scf` dialect.

use dark_lang_dil::testing::round_trip;

#[test]
fn if_with_both_arms() {
    round_trip("scf.if %c { ^t: ctrl.yield %a : !i32 } { ^f: ctrl.yield %b : !i32 }");
}

#[test]
fn if_with_one_arm() {
    // The else arm is optional — `op_tail` takes as many region groups as appear.
    round_trip("scf.if %c { ^t: ctrl.yield %a : !i32 }");
}

#[test]
fn if_without_a_yielded_value() {
    round_trip("scf.if %c { ^t: ctrl.yield }");
}
