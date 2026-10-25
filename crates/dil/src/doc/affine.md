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
