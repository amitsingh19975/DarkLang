# Attributes

An attribute value is one of the forms below. They nest freely (a list of dictionaries of types).

| Form | Example | CST node |
|---|---|---|
| integer / float / string / char / bool | `42`, `2.5`, `"s"`, `'c'`, `true` | `Literal` |
| typed literal | `42 : i32`, `2.5 : f32`, `"s" : !my.str` | `Literal`, `:`, a type |
| dictionary | `{key = value, flag, "k k" = 1}` | `AttrDict` |
| list | `[1, "a", [2]]` | `AttrList` |
| type | `i32`, `tensor<4xf32>`, `!d.t`, `(i32) -> i32` | a type node |
| symbol reference | `@f`, `@outer::@inner`, `@"quoted name"` | `SymboldRef` |
| alias reference | `#config` | `AttrRef` |
| dialect attribute | `#affine.map<(d0) -> (d0)>`, `#my.attr<1, 2>` | `AttrValue` + the dialect's nodes |
| builtin attribute | `unit`, `dense<[1, 2]> : tensor<2xi32>`, `loc(...)` | `AttrValue` |

## Typed literals

A literal may carry its type: `1 : i32`, `2.5 : f64`, `true : i1`. An untyped integer is `i64`
and an untyped float `f64` by default (the converter decides; the CST only records the spelling).
Syntax that owns the `:` itself (an op's own type signature) uses
`Parser::attr_value_untyped`, which never consumes a type suffix.

## Dictionaries

```text
{a = 1, b = [2, 3], flag, "any key" = true, llvm.noinline}
```

Keys are names, strings or literals (dotted names allowed). A key without `=` is a unit attribute.
A trailing comma is allowed. A dictionary written `#{ ... }` is always a dictionary; see the brace rule
in [`operations`](crate::doc::operations).

## Symbols

`@name`, `@"any text"`, and nested references repeat the `@`: `@outer::@inner::@leaf`.
Each segment is a `Name` child.

## Dialect attributes

`#dialect.name<...>`. If the dialect registered a parser for `dialect.name`, it parses the body.
Otherwise the body is a generic comma separated list of attribute values. Written with `#`, so
`affine.map<...>` without it is a *type* named `affine`, followed by junk.

## Builtin attributes

Claimed by the builtin dialect when the identifier is first in attribute position:

| Spelling | Meaning |
|---|---|
| `unit` | the unit attribute |
| `dense<values> : type` | elements; the type is optional (the converter infers it) |
| `dense_resource<"blob"> : type` | elements stored out of line |
| `sparse<indices, values> : type` | sparse elements |
| `dense<["a", "b"]> : tensor<2x!x.y>` | string elements |
| `array<i32: 1, 2>` | dense array of integers or floats |
| `distinct[0]<attr>` | equal only to itself |
| `opaque<"dialect", "text">` | an attribute of an unregistered dialect |
| `loc(...)` | a location as an attribute (`#loc0 = loc("f.dil":1:2)`) |

Anything else that is a bare identifier in attribute position is a **type** (`{ty = i32}`).

## Inference

The CST accepts a missing type everywhere it is optional. The converter fills it in from usage:
`dense<[1, 2, 3]>` becomes `tensor<3xi64>`, `dense<[1 : i32, 2 : i32]>` becomes `tensor<2xi32>`, and
the shape comes from list nesting. Mixed element types and ragged lists are errors.

## There is no `array<...>` attribute

MLIR's `array<i32: 1, 2>` only avoids building a tensor type. Use a list (`[1, 2]`, or typed
`[1 : i32, 2 : i32]`) or `dense<[1, 2]> : tensor<2xi32>`.
