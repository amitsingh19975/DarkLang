# Types

```text
type ::= builtin-type | dialect-type | function-type
```

## Scalar builtin types: bare identifiers

```text
i1  i7  i32  i128  i4096     integers of ANY width, signless
f16 bf16 f32 f64 f80 f128    floats
index  none                  target-width integer, unit
```

The parser turns **any** bare identifier in type position into a `BuiltinType` named by that
identifier. It does not know which names are valid; the converter's table decides (`i` followed by
digits is an integer of that width, and a width above `u32::MAX` is an error there).

Integers are **signless**. `si32` and `ui32` do not exist: signedness belongs to operations
(`divsi`, `divui`, `cmpi slt`), which is how MLIR's `arith` already works.

## `ptr` and `any`

```text
ptr     an address: where, not what (see the `ptr` dialect)
any     a boxed value, with its type kept beside it (see the `any` dialect)
```

Both are bare words like `i32`, and both have the trait `type` only.

## Shaped builtin types

Claimed by the builtin dialect, which parses their `<...>`:

```text
tensor<4x8xf32>          static shape
tensor<4x?xf32>          `?` is a dynamic dimension
tensor<*xf32>            unranked
tensor<f32>              scalar tensor (element type only)
vector<4xf32>            fixed vector
vector<[4]xf32>          scalable dimension (brackets)
vector<2x[4]xf32>
memref<8x8xf32, #layout, 1>      trailing attributes: layout, memory space
tensor<4x4xvector<4xf32>>        nested element types
complex<f32>                     takes a type
tuple<i32, f32, tensor<2xi8>>    takes types
struct<x: f32, y: f32>           named fields, all present
union<i: i32, f: f32>            named fields, sharing storage
```

A dimension list is written without spaces (`4x8xf32`). The lexer splits it into glued tokens
(`4`, `x8xf32`); the CST keeps them in one `ShapeDims` node and the converter splits the text on `x`.
Because the element type can begin inside the last token (`x4xvector`), a glued `<...>` after the
dimensions belongs to that element type and nests as another `TypeParams`.

`complex` and `tuple` take plain types. The shaped three take a shape-or-type first and then
attributes. Scalable brackets are accepted on any shaped type; rejecting them outside `vector` is the
converter's job.

`struct` and `union` take `name: type` fields. They are structural: two field lists with the same
names, order and types are one type, and a repeated name is `E108`. Give one a name, and generics,
with `type.def`: `type.def @bits<T: type> = union<i: i32, f: T>`. The ops on them are in the
standard library chapter.

## Function types

```text
(i32, f32) -> i32
(i32) -> (i32, f32)
() -> ()
((i32) -> i32) -> ((i32) -> i32)
```

The inputs are always parenthesised. The result is one type, or a parenthesised list. A function
type is also a valid attribute value.

## Dialect types

```text
!dialect.name
!dialect.name<param, ...>        generic parameters: attribute values
!dialect.name(a, b)              the dialect's own syntax, if it parses its own
!alias                           a type alias reference
```

Lookup order for `!name` is the same as for attributes: a declared alias, then the dialect that owns
the name, then generic `<...>`. A name followed by `<` is never an alias reference (aliases take no
parameters).

## Where types appear

Everywhere an attribute can (a type is an attribute), after `:` in typed literals, memory operands and
op signatures, in `ins/outs` of an asm block, in block arguments (`%a: i32`), in function types,
and as the right side of a type alias.

## Nesting

Types nest at most 128 levels (`Parser::nested`); deeper input is one error and the rest of the
construct is skipped, never a stack overflow.
