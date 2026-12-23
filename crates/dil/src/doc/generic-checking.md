# Checking ownership before generics are expanded (plan)

Status: **plan, nothing built** (2026-12-23).

## Goal

A generic function's ownership is checked once, where it is written (goal 1 of [generics.md](generics.md)). An error names
the generic, is reported once, and no instance fails later.

## Today

- DIL can hold a generic function (`gen` dialect) and checks its body before specialization.
- The Dark front end expands generics itself, so DIL receives instances. It keeps a function generic only when
  `can_lower_generic_core` and `can_call_generic_dil` (`frontend/src/lower/generic.rs`) allow it. In the Aether app
  none did: 3,621 of 6,015 functions were extra copies of a generic (21% of the lines).

## What keeps a function from staying generic

| Rule today | What it needs |
| --- | --- |
| a type argument that needs drop | a `gen.drop` op, and a meaning for it per instance |
| a type argument passed by pointer, or zero sized | a calling convention chosen at specialization |
| closures in the body | closures lifted as generic functions with the same parameters |
| `#ir`, `#run`, `#insert`, `::` constants in the body | stay per instance (no change) |
| trait calls, `Fold`, witness nodes | `trait.impl` in DIL (open in generics.md) |
| literals of a parameter type other than 0 and 1 | `gen.const` |
| methods of enums, packed or transparent structs | the same types supported under a parameter |
| `@inline`, `@cost`, `@export`, mode binders, packs | stay per instance (no change) |

## What the check must assume about `T`

With nothing known of `T`, the check takes the strictest case: a `T` value is moved and not copied, must be dropped or
handed on, and may point at memory (so it can carry a borrow). `mentions_generic` (`ownership/leaves.rs`) is where DIL
treats a parameter today; each rule that asks a type whether it owns or points must answer "it may" for a parameter.
A `Copy` bound removes the move and drop duties.

This rejects some code that compiles today because every instance used so far happened to be safe. The standard library
has to be run through it first, and each rejection either fixed or given a bound.

## Stages

1. **Measure the rejections.** Lower every std generic with abstract parameters, run `verify-ownership` on it, count the
   errors. No behaviour change. This decides whether the rest is worth doing.
2. **Check generically, expand as today.** A check-only lowering of each generic; instances are no longer reported.
   No change to code generation.
3. **Keep more functions generic** in the module itself, one row of the table at a time, each with native and VM parity
   tests. This is what shrinks the module.
4. Stop `verify-ownership-instances` from reporting what stage 2 already covers.

Stages 1 to 3 are front-end lowering work.

## Speed

The allocator analysis was sped up on 2026-12-23 without any of this (rebuild of the Aether app after a one-string
edit: 7.7 s to about 5 s, of which checking 6.2 s to 3.5 s).

- Stage 2 alone saves nothing: it adds a lowering of each generic, and the whole-program allocator analysis still sees
  every instance. Skipping the per-function check of copies was measured: 2,306 functions instead of 5,917, same 1.77 s.
- Stage 3 makes the module smaller, so the analyses over it shrink too. By line share that is at most about a fifth; not
  measured.
- The analysis also has to run on a generic module: what a generic callee does to an allocator reached through a `T` is
  not known, and must be taken as "anything" or summarized per parameter.
