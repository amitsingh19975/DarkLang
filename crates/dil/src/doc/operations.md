# Operations

An operation is `[results =] name body [loc(...)]`. There are two syntaxes for the part between.

## Statements and where they end

There is no terminator. A statement ends where its parser stops, and the next token starts the next
one. Because every custom op parser knows exactly what it consumes, `ret` followed by `mov` is never
ambiguous. Statements may be separated by `;`, which is ignored. Newlines mean nothing outside asm
bodies.

Statement starts (used for recovery): `%a =` (a result list, recognised by the `=` that ends it),
a quoted name followed by `(`, a dotted name (`dialect.op`), the builtin `module`, and a block label
`^name:` / `^name(...):`.

## Results

```text
%a = op ...
%a, %b = op ...
%r:2 = op ...              a group of two results; members are used as %r#0, %r#1
```

Values are `%name`, `%0`, `%arg0.1` (glued dots). A use of a group member is `%r#1` with the `#`
touching both neighbours.

## Generic form

Parsed entirely by the core, so it works for any dialect, registered or not:

```text
%r:2 = "dialect.op"(%a, %b)          operands (always parenthesised)
         [^bb1(%x : i32), ^bb2]      successors (optional)
         <{prop = 1}>                properties (optional)
         ({ ... }, { ... })          regions (optional)
         {attr = 2}                  attributes (optional)
         : (i32, i32) -> (i32, f32)  the function type (required)
         loc("f.dil":1:2)            location (optional)
```

The parts appear in this order. The name is a string; its dotted spelling is one token.

## Custom form

```text
%0 = arith.addi %a, %b : i32
%0 = test.load %m[%i, %j] : memref<4x4xf32>
test.func private @f(%a: i32) -> i32 attributes {x} { ... }
```

The core parses the result list and the dotted name; the owning dialect's `parse_op` parses everything
after the name (up to a trailing `loc(...)`, which the core parses). An unknown name in a registered
dialect, or in no dialect, is **one** error with did-you-mean suggestions, and parsing resumes at
the next statement. The generic form always parses.

## Regions and blocks

```text
{ ops... }                              entry block without a label
{ ^bb0(%a: i32, %b: f32): ops...  ^bb1: ops... }
```

A block is an optional label (`^name`, `^0`), optional typed arguments, `:`, then operations until
the next label or the closing `}`. Block arguments are typed individually: `%a: i32`.

`^` at the start of a statement is a **label** (`^name:` or `^name(...):`); inside an operation it is a
**successor**, parsed by that op. The lookahead for a label is `^name` + optional balanced `(...)` + `:`.

## Successors

```text
^bb1
^bb1(%x, %y)                 operand types are optional: they repeat what %x, %y already say
^bb1(%x, %y : i32, i64)      or spelled out
```

## Attribute dictionary or region? The brace rule

Both start with `{`. MLIR needs an `attributes` keyword to tell them apart. Here the contents decide:

| Contents of `{ ... }` | Reading |
|---|---|
| starts with a block label, or an operation | region |
| a key followed by `=`, `,` or `}` (`{ a = 1 }`, `{ flag }`, `{ "k" }`, `{ llvm.align = 8 }`) | attributes |
| nothing (`{}`) | an empty region |
| a lone dotted name (`{ llvm.noinline }`) | a region (it could be an op with no operands) |

`#{ ... }` is **always** an attribute dictionary, which settles the ambiguous cases (and after an
operation's signature it stands for `attributes { ... }`: `func.func @f() -> i32 #{target = {arch = "x86_64"}} { ... }`):
`#{}` is the empty dictionary and `#{ llvm.noinline }` the unit attribute. A dialect parser calls
`p.opt_attr_dict()` before its region and gets this rule; `p.brace_kind()` exposes the decision.
The generic form never needs it: its regions are inside `({ ... })`.

## `module`

The builtin dialect owns it:

```text
module { ops }
module @name { ops }
module @name attributes {k = 1} { ops }
```

It is an ordinary operation with one region. Operations may also appear directly at file level.

## Locations

```text
loc("file.dil":3:5)              file, line, column
loc("name")                      a name
loc("name"(loc-inner))           a name with a child location
loc(unknown)
loc(callsite(callee at caller))  nested locations are written without `loc(`
loc(fused["a", "b":1:2])         several locations
loc(fused<"meta">[...])          with metadata
loc(#alias)                      an alias: #l = loc("f.dil":1:2)
```

A trailing `loc(...)` may follow any operation or block argument. Locations are optional everywhere
and can be aliased and reused.

## CST nodes

`Op`, `ResultBindList`, `ValueDef`, `ValueUse`, `Name`, `OperandList`, `Successor`, `SuccessorList`,
`Properties`, `RegionList`, `Region`, `Block`, `BlockLabel`, `BlockArgList`, `BlockArg`, `ParamList`,
`ParamItem`, `TypeSign`, `Loc`, `LocFile`, `LocName`, `LocUnknown`, `LocCallsite`, `LocFused`,
`LocRef`. The `Op` node carries `OpInfo { kind, name }`, where `kind` is `Known { name, dialect }` or
`Unknown(name)`.
