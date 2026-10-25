//! Round-trip coverage for every `arith` op.
//!
//! `round_trip` asserts the printed IR re-parses to byte-identical IR. Values may
//! be used before definition (the converter defers use-def resolution), so these
//! sources need only be structurally lossless.

use dark_lang_dil::testing::round_trip;

/// Every binary op name the dialect classifies as `arith.Binary`.
const BINARY: &[&str] = &[
    "add", "addi", "addf", "sub", "subi", "subf", "mul", "muli", "mulf", "div", "divi", "divsi",
    "divui", "divf", "rem", "remsi", "remui", "remf", "and", "andi", "or", "ori", "xor", "xori",
    "shl", "shli", "shr", "shrsi", "shrui", "max", "min",
];

const CAST: &[&str] = &[
    "extsi",
    "extui",
    "extf",
    "trunci",
    "truncf",
    "sitofp",
    "uitofp",
    "fptosi",
    "fptoui",
    "bitcast",
    "index_cast",
];

#[test]
fn binary() {
    for op in BINARY {
        round_trip(&format!("%r = arith.{op} %a, %b : !i32"));
    }
}

#[test]
fn unary() {
    for op in ["neg", "negf"] {
        round_trip(&format!("%r = arith.{op} %a : !i32"));
    }
}

#[test]
fn select() {
    round_trip("%r = arith.select %cond, %a, %b : !i32");
}

#[test]
fn compare() {
    for op in ["cmp", "cmpi", "cmpf"] {
        round_trip(&format!("%r = arith.{op} eq, %a, %b : !i1"));
    }
}

#[test]
fn constant() {
    for op in ["const", "constant"] {
        round_trip(&format!("%c = arith.{op} 42 : !i32"));
    }
}

#[test]
fn cast() {
    for op in CAST {
        round_trip(&format!("%r = arith.{op} %a : !i32 to !i64"));
    }
}

#[test]
fn with_attributes() {
    round_trip("%r = arith.add %a, %b : !i32 #{ nsw, fast = true }");
}
