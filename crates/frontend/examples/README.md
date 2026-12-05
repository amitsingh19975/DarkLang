# Dark (`.dk`) Examples

Runnable Dark programs in `crates/frontend/examples/` demonstrating language and optimizer features. Run any file from the repo root with:

```sh
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/<file>.dk --run main [args...]
```

Pass `--release --dump-ir` to inspect the optimized DIL after `OPT` (including Stage 1 `hl-egraph` algebraic rewrites, devirtualization, inlining, and LICM).

## Files

| Example | Features Demonstrated |
|---|---|
| `example1.dk` | Compile-time `Code` macros, `#code { ... }` quotes, `#insert(...)` splices, variadics, `assert`/`debugAssert`, and `.dark/expansions.dk` |
| `rewrite_algebra.dk` | `rewrite(...)` with bidirectional `<=>` commutation, involution (`=>`), and `extend` method-call syntax (`xs.myRev().myScale(k).myRev()` -> `xs.myScale(k)`) |
| `rewrite_facts_and_cost.dk` | `@fact Sorted` e-class lattice propagation, `@cost(work = .nLogN / .linear / .logN)`, redundant `sortVec` elimination, and demand-lowered `contains` -> `binarySearch` upgrade |
| `rewrite_unique_and_join.dk` | `Unique(xs)` linear buffer donation (`mapInPlace`) vs shared-use safety, multi-pattern join (`mySin` + `myCos` -> 1 shared `mySinCos` via DAG `@cost(cycles = ...)`), and `Range(x).lo >= 0` eliding `myAbs` for `i64 within 0..=100` |
| `rewrite_inferred_cost.dk` | Zero-`@cost` rewrites: automatic `(alloc, work, cycles)` inference upgrading a `for` loop (`linearScan`) to a halving `while` loop (`binaryScan`) and fusing `partA` + `partB` into `bothParts` |
| `enums_and_within.dk` | Payload enums with Rust-style niche layout, exhaustive `match`, `Option(T)`, and `T within lo..=hi` refined integer types |
| `closures_and_keypaths.dk` | Structs, `extend` methods, shorthand closures (`{ $0 * 2 }`), and zero-allocation typed key paths (`\Box2.size.y`, `b[kp]`) |
| `modes_and_arrays.dk` | Parameter modes (`in`, `inout`, `out`), call-site `&` mutation markers, `FixedArray`, and `for` loops |
| `traits_and_generics.dk` | Traits, `extend Type: Trait` conformances, and monomorphized generic functions (`some Trait`) |
| `rls_copy_elision.dk` | Result Location Semantics (guaranteed copy elision), NRVO, and multi-hop SRET forwarding for large structs |
| `phase5_simd_soa_spec.dk` | Speculative `Contiguous` stride-1 guard feeding `rewrite`, `reorder` struct AoS -> SoA cold-field splitting, and niche-encoded `Option(NonZero(u32))` loops |

## Quick Commands

```sh
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/rewrite_algebra.dk --run main --arg 12 --arg 4 --release --dump-ir
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/rewrite_facts_and_cost.dk --run main --arg 5 --arg 2 --arg 7 --release
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/rewrite_unique_and_join.dk --run main --arg 7 --arg 10 --arg 3 --arg 42 --release
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/rewrite_inferred_cost.dk --run main --arg 8 --arg 3 --release --dump-ir
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/enums_and_within.dk --run main --arg 25
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/closures_and_keypaths.dk --run main --arg 3 --arg 4
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/modes_and_arrays.dk --run main --arg 10
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/traits_and_generics.dk --run main --arg 6
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/rls_copy_elision.dk --run main --arg 10 --release --dump-ir
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/phase5_simd_soa_spec.dk --run main --arg 16 --arg 1 --release --dump-ir
```
