# Types

```text
type ::= builtin-type | dialect-type | function-type
```

## Scalar builtin types: bare identifiers

```text
i1  i7  i32  i128  i4096     integers of ANY width, signless
f16 bf16 f32 f64 f80 f128    floats
tf32                         19-bit float, stored as an f32
f8E5M2 f8E4M3 f8E4M3FN f8E4M3FNUZ f8E4M3B11FNUZ f8E5M2FNUZ f8E3M4 f8E8M0FNU
f8E5M3FNU                    unsigned: 5 exponent, 3 mantissa bits, a negative is NaN
f6E2M3FN f6E3M2FN f4E2M1FN   OCP micro-scaling floats (a byte each in memory)
index  none                  target-width integer, unit
```

The parser turns **any** bare identifier in type position into a `BuiltinType` named by that
identifier. It does not know which names are valid; the converter's table decides (`i` followed by
digits is an integer of that width, and a width above `u32::MAX` is an error there).

The small floats are modeled by `Format` (exponent, mantissa, bias, NaN style): arithmetic rounds the result to the grid (nearest-even; overflow is infinity, NaN, or
saturates by the format). They live in the VM and in memory; the JIT does not take them, so a function using one stays in the VM. `none` is a `struct` with no fields and `tuple<..>` a struct named by position. `siN`/`uiN`/`mxi8` are
storage types: they parse, print, and sit in memory (a `builtin.unrealized_conversion_cast` joins them to `iN`); `arith` works on `iN` as in MLIR.
`token` carries nothing and has no size; `opaque<"dialect", "text">` is a type of an unregistered dialect, equal only to the same text.

`iN` is **signless**, as in MLIR: it has no sign of its own, and the operation applied is what gives it one (`divsi` and `divui`, `shrsi` and `shrui`, `extsi`
and `extui`, `cmpi slt` and `cmpi ult`). There are no `siN` or `uiN` types: a front end for a language with unsigned integers uses `iN` and the `…ui` operations,
and a message writes an integer as signed unless it says `{%x:u}`.

## `!llvm.ptr`

```text
!llvm.ptr   an address: where, not what (see the `llvm` dialect in `stdlib`)
```

A dialect type of `llvm`, as in MLIR; there is no bare `ptr` word. It has the trait `type` only.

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
struct<x: f32, y: f32>           named fields, C's layout
struct<reorder, a: i8, b: i32>   a word first says how it is laid out in memory
struct<[reorder, packed], a: i3, b: i5>   two words in brackets
```

A dimension list is written without spaces (`4x8xf32`). The lexer splits it into glued tokens
(`4`, `x8xf32`); the CST keeps them in one `ShapeDims` node and the converter splits the text on `x`.
Because the element type can begin inside the last token (`x4xvector`), a glued `<...>` after the
dimensions belongs to that element type and nests as another `TypeParams`.

`complex` and `tuple` take plain types. The shaped three take a shape-or-type first and then
attributes. Scalable brackets are accepted on any shaped type; rejecting them outside `vector` is the
converter's job.

`struct` takes `name: type` fields, and before them the words of its layout, which the front end chooses per type:

- none: C's layout, and `!llvm.struct`'s. The fields in the order written, each at the next multiple of its alignment, the whole
  padded to the largest alignment. Everything shared with C or LLVM is this: `!llvm.struct<(i32, f32)>`, a memref's descriptor, the
  type-information records, a struct a C function takes.
- `reorder`: the fields placed by decreasing alignment (a stable sort: fields of one alignment keep their order), so no padding lies
  between them. The type keeps the order written (`struct.make` takes the fields as written, `struct.extract` names one); only the
  offsets move. This is how a generic struct gets the best order for each instance: the rule runs on the instance's types.
- `packed`: as Zig's `packed struct`, **one integer** of as many bits as the fields hold, the first field in the least significant
  bits, on every target: `struct<packed, a: i3, b: i5>` is an `i8` with `a` in bits 0..3 and `b` in bits 3..8 (so it is how a
  bitfield is written). It holds integers, floats, pointers and other packed structs, at most 128 bits; a field of it has no address
  (`memref.field` of one is refused). `lower-packed` makes it the integer.
- `[reorder, packed]`: packed, the widest field first.

`layout.size_of`, `offset_of` and every lowering use the same rule (`ir/layout.rs`). The layout is part of the type:
`struct<packed, a: i8>`, `struct<reorder, a: i8>` and `struct<a: i8>` are three types. A tuple is a struct whose fields are named
by position, so `tuple<A, B>` is `struct<0: A, 1: B>`, `tuple<reorder, A, B>` is `struct<reorder, 0: A, 1: B>`, and a struct of
positional fields prints as a tuple.

There is no union type. A front end holds a union as its storage, as Rust does: an integer when it is as large as its alignment of
1, 2, 4, 8 or 16 bytes, otherwise `array<size/align x i(align*8)>`; a field is stored into a slot of the storage and loaded back
(`llvm.alloca`, `llvm.store`, `llvm.load`), which LLVM's SROA turns into a bitcast or an `extractvalue`. An enum is a `struct` of a
tag and that storage.

**Byte order.** Memory holds a multi-byte integer as the target does (`TargetSpec::is_little_endian`), and values in
registers have no byte order. So `arith.bitcast` of a float and an integer, and the bit positions of a packed struct,
mean the same everywhere, while storage written as one type and read as another follows memory: a narrower one is the low bytes
on a little endian target and the high ones on a big endian one. Data in the other byte order is converted with `math.bswap`,
never through types.

Structs are structural: two field lists with the same names, order, types and layout are one type, and a repeated name is `E108`.
Give one a name, and generics, with `type.def`: `type.def @pair = struct<reorder, a: !gen.t<0>, b: i8>`. The ops on them are in
the standard library chapter.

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
