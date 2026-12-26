# Affine maps and sets

Affine attributes belong to the `affine` dialect, which parses its own syntax.

```text
#affine.map<(d0, d1)[s0] -> (d0 + s0, d1 floordiv 2)>
#affine.set<(d0)[s0] : (d0 - 5 >= 0, s0 - d0 == 0)>
```

## Syntax

```text
map  ::= '(' dims ')' [ '[' symbols ']' ] '->' '(' expr, ... ')'
set  ::= '(' dims ')' [ '[' symbols ']' ] ':' '(' constraint, ... ')'
dims, symbols ::= name, ...             any identifiers: (i, j)[n] -> (i + n)
constraint ::= expr ('>=' | '<=' | '==') expr
```

Names in the signature are arbitrary and are numbered by position (`d0`, `s0`) when printed.
Results are always parenthesised. `==` is written with two `=` tokens.

## Expressions

Operators, loosest to tightest, all left associative:

| Level | Operators |
|---|---|
| 1 | `+` `-` |
| 2 | `*` `floordiv` `ceildiv` `mod` |
| 3 | unary `-` |

Atoms are integers, names and parenthesised expressions. The parser is the shared Pratt driver
(`ExprGrammar`, see [`dialects`](crate::doc::dialects)).

## Semantics (the store)

Expressions, maps and sets are hash-consed in `AffineStore`, reached with
`ctx.extension::<AffineStore>()`. Equal expressions get equal ids.

- `floordiv` rounds toward negative infinity, `ceildiv` toward positive, `mod` is `a - b*floordiv(a, b)`
  (never negative for a positive divisor).
- Multiplication needs one operand free of dimensions (symbolic or constant); the divisor of
  `floordiv`/`ceildiv`/`mod` must be symbolic or a **positive** constant.
- Errors: non-affine product, dimensional divisor, non-positive constant divisor, overflow,
  out-of-range dimension or symbol, constraint/flag count mismatch.

## Simplification

The builders canonicalise as they build:

- constants fold; `x + 0`, `x * 1` and `x * 0` reduce;
- the constant moves to the right: `3 + d0` is `d0 + 3`; `(x + c1) + c2` is `x + (c1 + c2)`;
  `(x + c) + y` is `(x + y) + c`;
- `x + x` is `x * 2`; `(x * a) * b` is `x * (a*b)`;
- `(x * c) floordiv d` is `x * (c/d)` when `d` divides `c` (same for `ceildiv`);
- `(x floordiv a) floordiv b` is `x floordiv (a*b)`; the same for `ceildiv`;
- `(x * c) mod d` is `0` when `d` divides `c`; `(x mod a) mod b` is `x mod b` when `b` divides `a`.

A property test checks that simplified expressions evaluate like the unsimplified ones.

## Printing

`store.display_map(id)` prints `affine.map<...>` (the body of the attribute; write `#` in front in
source). Sums with a negative term print as a subtraction (`d0 - s0 * 2`); a constraint
`l <= r` is stored as `r - l >= 0` and prints that way.

## CST to store

`elaborate_attr(cst, buf, store, attr_value) -> AffineAttr` turns a parsed literal into ids. It
resolves the signature names, builds the expressions with the simplifying builders, normalises
constraints, and reports unknown or duplicate names, bad numbers and every `AffineError`, each with the
token that caused it. `eval_map` and `set_contains` evaluate a map or set at concrete points.

Nothing calls it yet: it is for the CST -> IR converter. See [`differences`](crate::doc::differences)
for the discussion of building ids during parsing instead.


## Subscripts

`affine.load`, `affine.store`, `affine.vector_load`, `affine.vector_store` and `affine.prefetch` take their indices as MLIR writes
them, as expressions over values in `[ ]`, or with the map written out (`, #affine.map<…>(%dims)[%symbols]`):

```text
%x = affine.load %m[%i + 1, %j * 2] : memref<?x?xf32>
affine.store %x, %m[symbol(%n) + %i, 0] : memref<?x?xf32>
```

A value is a dimension of the map, numbered in the order they first appear; `symbol(%n)` is a symbol. The operators are `+`, `-`,
`*` (one side a constant), `floordiv`, `ceildiv`, `mod` and unary `-`. The text prints back as the map and its operands. A product
of two values is not affine and is refused, and the number of expressions is the rank of the memref.


## Loop transformations

`affine-loop-fusion`, `affine-loop-interchange`, `affine-loop-tile`, `affine-loop-unroll` (and `affine-loop-fission`, which undoes
fusion and is not run by default) cut and order loops for the cache. No standard pipeline runs them (MLIR optimizes); run them by name with `--pipeline`,
while the loops are still `affine.for`. A dependence analysis (`passes/affine_opt.rs`) decides what is legal: for two accesses to one
memref it finds, a subscript at a time, the distance of each loop (exact when a loop variable has one coefficient on both sides, *any*
otherwise), and a transformation that would run a dependence backwards, or that depends on one of unknown distance, is not done.

* **Fusion** joins adjacent loops over one range when no iteration of the second needs what a later iteration of the first writes.
* **Fission** gives each group of statements that share no value a loop of its own, when no dependence runs from a later iteration of a
  later statement to an earlier one.
* **Interchange** puts the loop that walks the last subscript innermost (stride 1) in a perfect nest of constant bounds, when every
  dependence still goes forward.
* **Tiling** cuts a perfect nest whose loops can be taken in any order (every distance `>= 0`) into tiles, with a loop of tiles
  outermost and the nest inside, its end cut by `affine.min`. A tile is the side whose three live `f32` arrays fit the first data
  cache of the target (`TargetSpec::l1_data_bytes`): 32 on a 32 KiB cache, 64 on Apple's 128 KiB.
* **Unrolling** writes out a loop of 4 iterations or fewer (each with its own constant); repeats the body of any other innermost
  loop of constant bounds by the largest of 4, 3 or 2 that divides its trip count; and for a long one that nothing divides, by 4
  with the iterations left over in a loop after it. A copy reads the variable as `iv + k * step`, which the analysis reads through.
* **Unroll and jam** (`affine-loop-unroll-jam`) unrolls the outer loop of a perfect nest by 4 or 2 and fuses the copies of the inner
  loop, unless a dependence goes one outer step on and backwards in the inner loop.
* **Scalar replacement** (`affine-scalrep`) makes a load of what was stored or loaded a moment ago in the block that value, unless a
  store that may be to the place came between.
* **Skewing** (`affine-loop-skew`) turns a dependence that goes backwards in the inner loop of a perfect nest into
  a forward one by running the inner loop over `j + f * i` (the least `f` up to 4). The inner loop's range then moves with `i`. `affine-loop-tile`
  cuts such a nest over the box that holds it (inner range = `affine.max`/`affine.min` of the tile and the moving range);
  interchange does not handle it. Run skew by hand before tiling.
* `layout.cache_size {level = N}` is the bytes of cache level N of the target (0 if there is none).

The target's caches (`TargetSpec::cache_levels`) are asked of the system for the host (`sysctl` on macOS, `/sys` on Linux, `GetLogicalProcessorInformation` on Windows: compile-checked, never run) and
are generic levels for any other target (tuning per target comes later). Main memory is what lies past the last one; storage is not a level.

## Register tiling

`affine-loop-register-tile` is for a nest that gathers into `c[i][j]` over `k`, as a matrix product does. Run once per `k`,
such a nest loads and stores `c` once for every multiply-add, and that traffic limits it. The pass cuts `c` into blocks of
`rows` by `vectors * lanes`, loads a block into vector registers, runs the whole of `k` over it, and stores it:

```text
for kk step depth                                        only when `k` is longer than `depth`
for i step rows
  for j step vectors * lanes
    block = vector.load c[i + r][j + v * lanes]          for each r, v
    for k in kk .. kk + depth                            the block is carried by the loop
      block = block + splat(a[i + r][k]) * vector.load b[k][j + v * lanes]
    vector.store block
the columns, then the rows, that no whole block covers, as they were written
```

It applies when all of these hold:

- a perfect nest of three loops with constant bounds and unit steps, outermost in the function (any order of `i`, `j`, `k`);
- one store, to `c[i][j]`, and one load of `c`, of the same element;
- every other load is from another memref, and along `j` either stays or moves to the next element (`j` only in its last
  subscript);
- subscripts are the loop variables themselves or values from outside the nest;
- the arithmetic is `addf`, `subf` and `mulf` on `f32` or `f64`.

Each element of `c` still takes its `k`s in increasing order with the same operations, so the results are the same to the
bit, and no fast-math flag is needed. Like the other loop passes it takes two memrefs to be different memory.

The block follows the target: with 32 vector registers (AArch64, AVX-512) 4 vectors by up to 6 rows, with 16 it is 2 vectors
wide; a register is left for each load that walks along `j` and one for what is broadcast.

`depth` is half of the closest data cache in lines: a `k` reads one line of a load that jumps along it (`b[k][j]`), and
those of a cut then stay in the cache from one block to the next. Only `k` is cut; measured on a matrix product, blocking
the columns as well or copying `b` next to itself added nothing.

Not done: no vectors narrower than the block's are used for the columns that are left; the pass is not run by `shaped-schedule`.

