# Passes and pipelines

A **pass** reads or rewrites the program. A **pipeline** is a list of them, written as text.

## Optimizing

`simplify` folds constants, applies identities and removes dead code, and `gvn` merges values computed twice. Here
`(a + 0) * 4 + a * 4` becomes one shift.

```dil pass(simplify, gvn)
func.func @f(%a: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %four = arith.constant 4 : i32
  %unused = arith.muli %a, %a : i32
  %x = arith.addi %a, %zero : i32
  %y = arith.muli %x, %four : i32
  %z = arith.muli %x, %four : i32
  %r = arith.addi %y, %z : i32
  func.return %r : i32
}
```

```output
func.func @f(%a: i32) -> i32 {
  %r8 = arith.constant 3 : i32
  %r9 = arith.shli %a, %r8 : i32
  func.return %r9 : i32
}
```

```bash
dark dil --pipeline 'simplify, gvn' --dump-ir f.dil
```

## Seeing what a pass did

- `--print-ir-before <pass>` and `--print-ir-after <pass>` print the program around a pass (`all` for every one).
- `--print-ir-after-change` prints only when something changed.
- `--stats` counts what the passes did, and `--timing` says where the time went.
- `--verify-each` checks the types after every pass, so the pass that broke them is the one named.

## The standard pipelines

- `--check` verifies structure, types, ownership and purity, simplifies, and specializes generic functions.
- `--check --lower` then turns loops into blocks and branches, ready for the VM.
- `--run` checks and lowers, then interprets the function, compiling hot code.
- `-o app` compiles a native program through MLIR and LLVM.

The [verifier reference](irref-verify.html) describes each check.
