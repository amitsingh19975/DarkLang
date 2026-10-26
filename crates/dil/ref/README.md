# Parked code (not compiled)

`interp/` is a reference interpreter for the IR (values, `arith`, `func`, `cf`, `scf`, `memref`,
`tensor` and `affine.apply`/`affine.for` semantics) with its test suite in `interp/tests.rs`
(57 + 5 tests when it was last built, all passing).

It is parked here until it is wanted. To bring it back:

1. move `interp/` to `crates/dil/src/interp/` and add `pub mod interp;` to `lib.rs`;
2. move `interp/tests.rs` to `crates/dil/src/testing/interp.rs` and add `mod interp;` to
   `testing/mod.rs`;
3. it needs `pub(crate) mod attrs` in `parser/convert` (`real_to_f64`) and `testing::convert::Converted`
   to carry `ctx` (both are in place).

## Designs to implement

`parser/pass/`, `parser/analysis/`, `parser/rewrite/` and `instrument/` are scaffolds for the pass
manager, the analysis manager, the pattern rewriter and the instrumentation manager (they mirror their paths under `src/`). Read
`DESIGN.md` first: it has the decisions, where each folder goes, and a build order.
