//! Round-trip coverage for every `ctrl` op.

use dark_lang_dil::testing::round_trip;

#[test]
fn ret() {
    round_trip("ctrl.ret");
    round_trip("ctrl.ret %a : !i32");
    round_trip("ctrl.ret %a, %b : (!i32, !i32)");
}

#[test]
fn r#yield() {
    round_trip("ctrl.yield %a : !i32");
}

#[test]
fn br() {
    round_trip("ctrl.br ^bb(%a, %b)");
}

#[test]
fn cond_br() {
    round_trip("ctrl.cond_br %cond, ^then(%a), ^else(%b)");
}

#[test]
fn switch() {
    round_trip("ctrl.switch %val, ^default, [ (0, ^a), (1, ^b) ]");
    round_trip("ctrl.switch %val, ^default");
}

#[test]
fn unreachable() {
    round_trip("ctrl.unreachable");
}

#[test]
fn trap() {
    round_trip("ctrl.trap");
}

#[test]
fn assert() {
    round_trip("ctrl.assert %cond");
    round_trip("ctrl.assert %cond, \"boom\"");
    round_trip("ctrl.assert %cond, %msg");
}
