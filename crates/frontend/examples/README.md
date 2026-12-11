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
| `drop_and_raii.dk` | Automatic last-use `@drop`, recursive drop glue (structs, enums, `Box(T)`), dynamic drop flags, and `std.core.mem.{ drop, forget }` |
| `explicit_drop_and_defer.dk` | Method-only `@drop(.explicit, msg?)` linear types, nested linear fields & RAII guards, field-level wrapper/tuple consumption, monomorphized generic linear checks, `defer`, and move-aware auto-disarming `defer x.explicitDrop(...)` |
| `mode_polymorphic_index_and_box.dk` | Per-mode `Index` overloads (`in self` vs `inout self`), `std.box.Box(T)`, `TypeInfo` / `needsDrop(T)`, and compound `#if` specialization |
| `caller_return_and_try.dk` | Caller-scope non-local return (`@caller ret: Return(R)` + `return@ret`), pure-Dark postfix `?` (`Result`, `From` conversion, `Option`, chaining), `if-else` / `for` / `while` / `match` / closures, and auto-disarming linear `defer` across `?` |
| `fallbacks_and_loc.dk` | `a ?? b` defaults, `?? return` / `?? continue`, `?? { ... }` and `?? { |e| ... }` blocks, `$err`, postfix `?`, and run-time `#loc` |
| `os_and_buffered_io.dk` | `UninitBuffer(u8, N)` stack storage, freestanding `std.core.io` (`Writer.fixedUninit`, `splatByte`, `Reader.fromStr`, `readLine`, `CountingWriter`, `copy`), safe `std.os` (linear `@drop(.explicit) OwnedFd`, `FD_CLOEXEC` `pipe`, `writev`, `readUninit`), and OS-backed `std.io` (`File`, vectored `writev` drains, `readFile`/`writeFile`, `stdoutWriter`, `OsError` -> `IoError` via `?`) |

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
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/drop_and_raii.dk --run main --no-jit
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/explicit_drop_and_defer.dk --run main
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/mode_polymorphic_index_and_box.dk --run main --arg 10 --no-jit
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/caller_return_and_try.dk --run main --no-jit
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/os_and_buffered_io.dk --run main --no-jit
cargo run -p dark-lang-cli -- --lib-dir crates/frontend/src/stdlib crates/frontend/examples/fallbacks_and_loc.dk --run main --no-jit
```
