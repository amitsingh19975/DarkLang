# Front-end language: syntax and extension design (draft)

Status: design only, nothing here is built. First written 2026-11-23 from the design discussion, revised the same day
(one annotation syntax, explicit compiler bindings, table-based matching), and extended with the single-pass grammar,
the task scheduler and the parser machine (sections 16 to 18), then generics, traits, calls, operators and trust
(sections 19 to 27), then control flow, ranges, arrays, variadics, constraints, vectors, `match` and loops (sections 31 to 38), and on
2026-11-27 enums, compile-time code, closures, errors as values (`Result(T, E)`), inferred function facts instead of an effect system, and line ends
with the jumps (sections 39 to 44), and on 2026-11-28 source locations at run time (section 45). This file is not wired into `mod.rs`: it describes the
front-end language that lowers to DIL, not DIL itself. Names marked *(placeholder)* are not decided; section 30 lists
every open point.

## 1. Principles

- Surface syntax is data. A `fn.syntax` declaration evaluates to an ordinary value that can be read, built and
  transformed by comptime code.
- Everything that can be written in the language is written in the language, like Swift: the compiler provides
  primitives, the standard library defines the types (`u8`, `Array`, `Optional`, the syntax data model).
- Anything the compiler exposes is declared in the language and bound to the compiler by an explicit attribute, so
  there is no hidden table: the declaration is readable source and the compiler checks it.
- One annotation syntax: `@name(args)`. It carries flags, layout, versioning and compiler bindings alike.
- Imports are explicit and nothing is implicit. The compiler's host namespace is imported like any module,
  `builtin :: use @compiler(builtin)`, and only the stdlib's `compiler` module tree may write that.
- The IR is part of the language: `fn.ir` bodies and `#ir` snippets use the existing DIL text syntax, and language
  types and IR types convert into each other.
- Operators are declared as data (`@operator`, one declaration per token and fixity, fixed precedence groups) and
  overloaded with ordinary functions (`fn.op`); the lexer never consults the grammar (section 22).
- No native plugins, no `dlopen`, no generated Rust. Syntax rules are pure data.

## 2. Lexical

```text
// comment
for  <  =>           in an item position of `fn.syntax` a word or an operator is a token, with the kind the lexer gave it (section 9)
"("  ","            a token that is part of the list syntax is written as a string: it must lex as exactly one token (a char literal is 'x')
"text {x}"           a string; `{x}` puts the value of `x` in it (section 2, "Strings")
#"text {x} #{y}"#    a raw string: `"`, `\` and `{` are text; only `#{y}` and `\#n` are special
%x  @x               SSA name / symbol inside IR
@name(args)          an attribute or a value directive (section 3)
.x                   implicit member of the expected type (an enum variant or a static function)
.{ a = 1 }           a struct literal of the expected type (`T.{ a = 1 }` with the type written; shorthand `.{ a }` for `.{ a = a }`)
\T.x / \.x           a key path to a field, nested field chain, tuple index, or method (`\User.address.city`, `\.name`, `\Writer.write`; section 47)
expr#name            a capture: `name` is the place of `expr` as a `Loc` (glued to the operand before it; section 45)
```

`.x` is an implicit member expression, as in Swift. Given an expected type it resolves to a variant or static function
of that type. When the expected type is an enum with no variant or static function of that name, it looks through the variants that hold
one payload, at any depth, and requires exactly one match: where a `Kind` is expected, `.expr` is `.atom(.leaf(.expr))`.
Built so far: a variant, and a static function when called (`a: String = .new()`, `take(.at(4))`); a variant of the name wins.
A static function named without a call (`.origin`) and the look through payloads are not.

`.{ ... }` is the same for a struct literal: `.{ at = p, text = "the price" }` is a `Label` where a `Label` is expected, as `Label.{ ... }` is.
- Named fields only, with `=` (or field shorthand `.{ bytes }` for `.{ bytes = bytes }`, as in `T.{ }` and struct patterns, section 37); a field left out takes its default, so `.{}` is every default (and for any type satisfying `Default`, `T.{}` / `.{}` calls `T.default()`).
- A nested literal takes its type from the field: `.{ loop = .{ unroll = 4 }, grain = 64 }`.
- **A base gives the rest** (Rust's struct update): `A.{ a = 2, ..a }`, `.{ b = 3, ..defaults() }`, or bare `..` (`A.{ a = 2, .. }`, shorthand for `..A.default()`). `..base` comes last (E283) and is a
  value of the literal's own type; the fields written replace its fields, the others are its, and no field is left out.
  Structs whose fields all satisfy `Default` (with no `@invariant`) automatically implement `Default` (using `memset(0)` when trivially all-zero); opt out with `: ~Default` or override with `extend A: Default { ... }`.
- With no expected type it is an error at the `{` that asks for the type (`x := .{ a = 1 }`): there is no anonymous struct type.
- Because `.{` is glued to the type (`T.{ ... }`), struct literals are unambiguous even for lowercase types (`str.{ bytes }`) and inside `if`, `match`, `for`, or `where` heads (`if p == Point.{ x = 1 } { }`) with no parentheses needed.
Outside IR bodies `@name` starts an attribute or directive; inside an IR region `@name` is a symbol reference.

- `` `name` `` is a raw identifier (Kotlin/Swift style): it names `name` even when `name` is a reserved member (`Type`, `Info`) or the first token of a form in scope (`if`,
  `match`, `for`, `while`). It is allowed wherever an identifier is (declarations, fields, variants, parameters, member access). `` x.`Info` `` is a
  user member called `Info`, and `T.Info` (of a type) stays the record. Wrapping in backticks avoids any visual clash with Dark's `#if` / `#match`
  compile-time prefix or `expr#name` captures. The name in type information has no backticks.
- Naming (Swift's): types, including associated and nested ones, are PascalCase (the one library exception is the string view `str`, lowercase like
  the compiler's own `i32` and `usize` because it is written everywhere); fields, methods, functions, enum variants and attributes are camelCase
  (`.some`, `.wouldBlock`), so a variant never collides with the reserved `Type` and `Info` (a lint, section 30).
- `$` may continue an identifier (`a$b`) but never starts one, so `$T` is `$` then `T` (generic binders, section 19).
- Operators are maximal runs of operator characters, with a `.` allowed only in a run that starts with one; fixity comes
  from the whitespace around a token (section 22).
- Each token carries a newline-before flag beside its space-before flag. Nothing is inserted: the parser decides where a statement ends
  (section 44).
- A number followed by `.` and an identifier lexes as an integer, a dot and a name (`4.add(1)`); a fraction needs a
  digit after the dot.

### Strings

Plain strings (`"..."`) and raw strings (`#"..."#`) never interpolate — `{` and `}` are ordinary literal characters. Interpolation is opt-in with Python-style `f"..."` (and raw `f#"..."#`), using Rust-style `{{` / `}}` brace escapes inside `f"..."`.

| | `"..."` | `#"..."#` | `f"..."` | `f#"..."#` | `f##"..."##` |
|---|---|---|---|---|---|
| a value | none (literal) | none (literal) | `{x}` | `#{x}` | `##{x}` |
| an escape | `\n` | `\#n` | `\n` | `\#n` | `\##n` |
| a literal `{`, `}` | `{`, `}` | `{`, `}` | `{{`, `}}` | `{`, `}` | `{`, `}` |
| a literal `\`, `"` | `\\`, `\"` | written as is | `\\`, `\"` | written as is | written as is |

```text
s := "{"                                                      // plain string: no escaping needed for `{` or `}`
json := #"{"id": 1, "name": "a"}"#                            // plain raw string: completely literal
log(f"loaded {n} items in {ms} ms")                           // f-string interpolation
msg := f"{{ {n} }}"                                           // Rust-style `{{` / `}}` for literal braces in `f"..."`
f#"{"id": #{id}, "name": "#{name}"}"#                         // raw f-string: JSON with values, nothing escaped
Code.parse(f#"extend #{T} { get :: fn(self) -> i32 { return self.x } }"#)
#"first line\#nsecond, and a \n left as text"#
f##"a literal #{x} and ##{y} put in"##                        // one more `#` when the text holds `#{`
```

- **The escapes** are `\n`, `\t`, `\r`, `\0`, `\"`, `\'`, `\\`, `\xNN` and `\u{N}`, with the string's `#` after the `\`. There is no `\{` or `\}` escape in Dark strings: plain `"..."` needs no brace escaping at all, and `f"..."` uses Rust-style `{{` and `}}` (an unmatched `}` in `f"..."` is `E326`, and an unclosed `{` is `E251`). `f` glued to `"` or `#"` is reserved as the format-string introducer (not a user `fn.prefix`); `f` elsewhere remains an ordinary identifier. A string is a raw string when it starts with `#` (or `f#` for a raw f-string); `#"` is never `#` and a string.
- **A placeholder** holds an expression, with braces and strings (including nested `f"..."`) inside it; a `"` or `}` inside it does not end the string. After the
  expression, as in Python and Rust: `=` writes the expression's text first (`f"{x=}"` is `x=` and the value), and `:` starts a format spec
  (`f"{x=}"`, `f"{x:>8}"`, `f"{x:08.3}"`, `f"{x:x}"`). Section 46 has the spec and what writes the value. A `{` with no `}` and an empty `{}` are
  errors at the string. An `f"..."` with no placeholders (`f"hello"`, `f"{{a}}"`) resolves its escapes and produces a plain string literal.
- **What it is, by where it goes:**

  | The string | Where it is expected | It is |
  |---|---|---|
  | plain `"..."` / `#"..."#`, or `f"..."` with no placeholder | anything, or nothing (`s := "abc"`) | a literal: a `str` over immortal bytes (`FromStringLiteral`) |
  | `f"..."` whose placeholders are all known at compile time | anything | folded to one literal (`assert`'s message, section 40) |
  | `f"..."` with run-time values | `String`, or nothing (`s := f"{n} items"`) | a new `String`, allocated through the context (`FromInterpolation`) |
  | `f"..."` with run-time values | `Text` (`print`, `log`, `w.print`, `panic`, `assert`'s message) | nothing allocated: the pieces are written where they go |
  | `f"..."` with run-time values | `str` | an error: a `str` is a view of bytes that exist; write `String`, or pass it where a `Text` goes |

  So `s: str = "abc"` and `s: String = "abc"` are both fine, `s: String = f"{a}"` allocates, and `s: str = f"{a}"` is an error naming the two
  fixes. A message to `panic` or `cf.assert` lowers to the IR's format string, whose placeholders hold the values (`cf.assert %ok, f"{%x} of
  {%n:u}"`, as `base.dk` writes its overflow checks).
- A raw string replaces Rust's `r"..."` and `r#"..."#`: the `#` count is the only knob, as in Swift (`#"..."#`, `f#"..."#`).

### Characters and bytes

A character literal `'x'` is a Unicode scalar: its type is `char`, or a `u8` where an ASCII character is expected (`c: u8 = 'a'`). A `b` glued
to a character literal is a **byte literal**: `b'a'` is always a `u8`, whatever its context, so `c := b'a'` is a `u8` and `x: i32 = b'a'` is an
error.

```text
c := b'a'                  // u8, 97
nl := b'\n'                // the ASCII escapes work: \n \t \r \0 \' \\
top := b'\xFF'             // any byte is written \xNN: 255
match c { b'a' => 1, b'b'..=b'y' => 2, _ => 0 }   // literals and ranges are patterns, typed `u8`
```

- **One token.** `b'a'` is one character-literal token that starts at its `b` (its text keeps the prefix); a `b` that is not glued to the quote
  (`b 'a'`), or ends a longer name (`ab'c'`), is an ordinary name followed by a character literal.
- **What it holds.** One ASCII character, or a `\xNN` escape. `b'\xE9'` is `0xE9`; `b'é'` and `b'\u{1F600}'` are `E342` (the fix offers the
  `\xNN` for a Latin-1 character). A plain character literal still rejects `\x` (`E033`): that escape is a byte's.
- **From a `char` to a byte** is checked: `'a'.to(u8, .try)` (or `u8.tryFrom('a')`) is `.ok(97)`, and `.err(RangeError)` above `U+00FF` (`'é'` is `0xE9`).
  `'€'.to(u8, .wrap)` truncates to the low bits on request. The plain `c.to(U)` takes only integer types of 32 bits or more, which hold every `char`,
  so a narrow target can never lose the value silently.

## 3. Declarations and attributes

```text
name :: value                  constant, public by default
name: Type : value             typed constant (checks and folds `value` against `Type`, e.g. `CODE: i32 : 45`, `OK: Status : Status.{ code = 200u16 }`)
name := expr                   variable
name: Type = expr              typed variable
_ = expr                       discard a value or return value (evaluates `expr` for side effects)
_ := expr                      discard declaration (`_: Type = expr`, `_ :: value`, `fn(_: Type)` never bind `_` in scope)
T :: A | B                     union type (`|` on type values, section 19; not built: choices, section 35)

@private @inline
f :: fn(x: i32) -> i32 { ... }

@repr(packed)
S :: struct { a: i3, b: i5 }
```

- An **attribute** is `@name(args)` written before what it annotates: a declaration, an enum variant, a struct field,
  a union member, or a type-constructor expression (`return @typeInfo(...) @repr(transparent) struct { ... }`). Zero or more may precede
  it, on one line or stacked on lines above. The arguments are ordinary expressions; a compiler path is written
  unquoted: `@compiler(Parser.token)`.
- **Arguments are compile-time expressions, any of them.** Every argument of an `@` attribute, a value or statement directive
  and a `#` construct (`#if c`, `#match x`, `#for … in xs`, `#run f()`, `#insert(e)`) is evaluated at compile time, and may call any
  function: a literal, a constant, or `findLib("ssl")` that searches paths, reads the environment and picks by target. What the
  folder can compute it computes (literals, constants, one-expression type functions); the rest runs on the compile-time VM,
  lowered as any code is, and its result is read back as a compile-time value of the type the argument wants (`str` for
  `@library`, `@export`'s and `@import`'s `name`, `@deprecated`). A call that doesn't finish within its budget, or that recurses
  into what is being computed, is an error at the argument. A pure call (its value depends on its arguments alone: it reaches
  no library function unless that is `@pure`, and no mutable global) runs once for its arguments. What runs only at compile
  time isn't in the program.
  ```text
  findLib :: fn(name: str) -> str { ... }
  ssl :: @library(findLib("ssl"))
  @export(symbolFor("add")) add :: fn(a: i32, b: i32) -> i32 = a + b
  ```
- A **value directive** is the same `@name(args)` on the right side of `::`; it produces a compile-time value.
  `@fn.flavour` and `@intrinsicsApi` are available in the compiler tree only; `@paste` (section 6) and `@operator`
  (section 22) are open to everyone.
- A **statement directive** is `@name(args)` standing alone as an item or statement, with no declaration after it and
  no value (`@paste(..., as: .code)`).
- A name is exactly one of the kinds; using it in the wrong position is an error.
- Each construct states which attributes it accepts. An unknown or inapplicable attribute is an error that lists the
  valid ones for that target.
- **Four markers, one job each.** Every construct is marked the same way:

  | Marker | Means | Examples |
  |---|---|---|
  | `X(...)` | generic parameters of a type or function (strictly parameters, matching `fn(...)`) | `struct($T: type, $N: usize)`, `enum($T: type, $E: type)`, `struct.opaque($T: type = ())` |
  | `enum: T` | an enum's explicit backing discriminant integer type (matching `trait: Super`) | `enum: u8`, `enum: u2`, `enum($T: type): u8` |
  | `X.name` | a variant of the construct (its grammar or kind differs, and the checker enforces it), or a part valid only inside it | variants: `fn.syntax`, `fn.ir`, `fn.op`, `fn.trait`, `fn.gpu`, `for.parallel`, `struct.opaque`, `struct.comptime`, `enum.comptime`; a part: `for.reduce` |
  | `@attr` | a property, layout/ABI repr, or hint: the body grammar is unchanged | `@repr(c)`, `@repr(reorder)`, `@repr(packed)`, `@repr(reorder, packed)`, `@repr(transparent)`, `@repr(open)`, `@align(N)`, `@align(.cacheline)`, `@align(.page)`, `@private`, `@inline`, `@inline(always)`, `@inline(never)`, `@tailcall`, `@tailcall(must)`, `@tailcall(always)`, `@tailcall(never)`, `@noexit`, `@shadow`, `@since(N)`, `@deprecated("...")`, `@compiler(path)`, `@explicit`, `@unsafe`, `@unsafe(cond)`, `@drop`, `@typeInfo(...)` |
  | `#X`, `#[ ]` | compile time: a construct (a run, a quote, a splice), functions applied to a declaration | `#if`, `#match`, `#for`, `#ir`; `#run fib(30)`, `#code { x + 1 }`, `#insert(e)`, `#loc`, `#known(p)`, `price#p` (a capture); `#[flags]` (section 40) |

  Inside `X(...)` every item is a generic parameter (`$T: type`, `$N: usize`), matching `fn(...)`; memory layout and ABI choices live on `@repr(...)` (e.g. `@repr(c)`, `@repr(reorder)`, `@repr(packed)`, `@repr(reorder, packed)`, `@repr(transparent)`, `@repr(open)`), and an enum's backing integer type is written with `:` (`enum: u8`, `enum($T: type): u8`).
  An `@attr` is read by the compiler (what it means is the compiler's; its arguments may call any function, at compile time, as above);
  `#[f]` runs the compile-time function `f` on the declaration (section 40).
  The test between a variant and an attribute is whether it changes what you may write: `for.parallel` takes a `reduce` clause that `for`
  doesn't, `fn.ir` has an IR body; `@inline` and `@private` change nothing that is written. A construct has at most one variant and any
  number of attributes (`@inline @private f :: fn ...`); two variants that would combine are a new variant with its own name. A *part* is a
  statement valid only inside a construct's body, so it hangs off that construct's keyword instead of taking a word of its own (`for.reduce` inside
  `for.parallel`): the language reserves only its construct keywords, and a variable may be called `reduce`. Words that continue a construct inline
  (`else`, `=>`, `in`) are its own grammar and stay plain. `#` is
  separate because compile-time evaluation applies to every construct the same way. One exception: `using #if` keeps the keyword `using` (the
  same word as `using` on a field), section 31.
  `@private` also covers plain constants (`@private limit :: 10`); `@private(file)` limits a name
  to its file, and plain `@private` to its package (section 6).
- One paren group after `fn` is always the parameters.
- A dotted part is a variant (the table above). After `fn` it is a flavour (`fn.ir`, `fn.syntax`): it decides how the declaration is read and
  lowered. Attributes never change that.
- A function may be redeclared with a different signature, which makes an overload, resolved by argument types. Ties
  are errors. Only function flavours overload; any other redeclaration is an error.

## 4. Types and the mapping to the IR

Language types lower to IR types one to one, and IR types (`i64`, `index`, `!llvm.ptr`, `memref<...>`) are valid
language types. IR code can see layout, so the mapping is a contract.

```text
struct { a: A }            struct<a: A>             C (declaration) field order by default (`@repr(c)` is the same)
@repr(reorder) struct { … } struct<reorder, ...>    fields sorted by decreasing alignment to minimize padding
@repr(packed) struct { … } struct<packed, ...>      one integer of the fields' bits (Zig's packed struct); `@repr(reorder, packed)` sorts by decreasing bit width
union { ... }              iN or array<k x iA>      its storage (the IR has no union): a field is stored into a slot of it and loaded back
enum with payloads         struct<tag: iN, payload: storage>   a tag and the payloads' storage, plain fields (Zig's tagged union); no niche
@repr(packed) enum         iN                       the tag's bits and the widest payload's in one integer, a free pattern used for the tag
enum with no payloads      iN
tuple, function type       tuple<...>, function type
named tuple                struct<reorder, x: A, y: B>   a struct with no declaration: the names are its fields
@repr(transparent) struct   exactly its single field's IR type
@align(N | .preset) struct  padded `struct<...>` with effective alignment >= N (also valid on individual struct fields; presets: `.cacheline`, `.falseSharing`, `.simd`, `.page`, `.pointer`)
struct.opaque               no fields the language sees: with `@compiler(X)`, the compiler's type (an id: an integer, copy, `==`, hash);
                            without one, an incomplete type, used only behind a pointer (an FFI handle: no size, never a local or a field)
Foo<T> generic             type.def @Foo = ... (its parameters, `!gen.t<0>`, written where they are used)
compile-time-only types    no IR type: an error in any IR signature (below)
```

- Layout is declared, never guessed: a type's layout follows a fixed, documented rule, and `fn.ir` code that touches a
  type uses `layout.offsetOf`. Plain structs and tuples use C (declaration) field order by default (`struct<a: A, b: B>`,
  same as `@repr(c)` and `!llvm.struct`). Explicit layout modifiers opt into reordering or bit-packing: `@repr(reorder)`
  emits `struct<reorder, …>` (fields by decreasing alignment), `@repr(packed)` emits `struct<packed, …>`, and
  `@repr(reorder, packed)` emits `struct<[reorder, packed], …>` (fields by decreasing bit width). A generic struct keeps its
  word, so each instance is placed by its own types. A tuple is the struct of positional fields (`tuple<A, B>` is
  `struct<0: A, 1: B>`), laid out and optimized as any struct is.
- **Empty types take no room**, as Rust's: `struct { }`, `()` and a one-variant enum of no payload have size 0 and
  alignment 1, a field of one adds nothing to its struct, and an array of them is size 0. They have no unique address:
  two values of one may be at the same address, so code doesn't compare their addresses; a pointer to one is any
  non-null address of its alignment, and allocating one allocates nothing. (C++ gives an empty class size 1 so each
  has its own address; that is the cost Rust and this language don't pay.)
- **Tuples, named or not.** `(1, 2.0)` is a tuple, `(i32, f32)` its type; `(x = 1, y = 2.0)` is a named tuple, `(x: i32, y: f32)`
  its type. A name is the element's field: `p.x`, and `p.0` still reads it by position. Elements are all named or none (E252). A
  name makes one element a tuple (`(x = 1)`, `(x: i32)`), where `(e)` is only `e`; `(x = 1)` is never an assignment, as a call's
  `f(x = 1)` isn't. The names are part of the type: `(x: i32, y: i32)` is not `(y: i32, x: i32)`, nor `(a: i32, b: i32)`. An
  unnamed tuple converts to a named type of the same element types (`p: (x: i32, y: i32) = (1, 2)`), and a named one to the
  unnamed type; between two sets of names there is no conversion. A pattern binds by name in any order: `(y = b, x = a)`, or
  `(x, y)` by position. A named tuple is a struct with no declaration, so a function returns several named results
  (`-> (quot: i32, rem: i32)`) with no type to declare.
- **Unit is `()`**: the empty tuple, the type and its one value, as in Rust and Swift; there is no `unit` word. A function with no
  `->` returns it, a block whose last statement ends in `;` is it. It has no run-time value: a parameter, argument, local or
  result of `()` lowers to nothing (no IR parameter, no value), and a struct's `()` field is an empty struct in its layout.
- **No niche by default.** An enum is plain fields, as Zig's tagged union is: a tag and the payloads' storage, nothing hidden in
  a payload's spare bits. `Option(T)` is an enum, so it is `T` and a tag. Packing is asked for: `@repr(packed)` on an enum (and `Option(T)` of a
  `packed` payload) puts the tag in the payload's free patterns or spare bits, so `@repr(packed) E :: enum { a(i1), b(i31) }` is an
  `i32`, and a packed struct's fields take only the bits their range needs.
  - **The free patterns**, when packing is asked for: a type says which patterns it never holds (an integer by its range,
    section 24). A type with a range uses the first free pattern after `hi` (`u32 within 0..=100` is none at 101). A type with
    no range whose width does not fill its storage (`u7`, `u24`, `u31`) uses the largest pattern of its storage, all ones. A
    full-width integer has none, so its tag takes a bit. A field of `u32 within 0..=100` in a `packed` struct takes the 7 bits the
    range needs (stored as `x - lo`), and `?` of it is none at 101 in the same 7 bits.
  - Nesting works: `nicheOf(Option(T))` is `nicheOf(T)` with its first pattern taken.
  - It is the front end's decision per type, from the type information (`nicheOf(T)`, a comptime query; a type generic over
    `Option(T)` is decided when it is instantiated). The IR needs no word for it: a packed value is a plain integer.
- **Enum layout.** An enum with payloads is `struct<tag: iN, payload: S>` in C's order, so the tag is at offset 0; `S` is the
  payloads' storage (an integer when the largest payload is as large as its alignment of 1 to 16 bytes, otherwise
  `array<size/align x i(align*8)>`), and a payload is stored into a slot of it and loaded back, which LLVM turns into a
  bitcast or an `extractvalue`. `enum: u8` names the tag's type (the smallest that fits by default). A variant with a payload
  of struct type (`int(IntInfo)`) is an ordinary payload field of that type, like `some(Point)`: nothing is spliced, and the
  member structs stay real, addressable types (`TypeInfo`, section 25). `@repr(c)` on an enum is the same shape, the payload at its
  alignment, for interop. A generic enum whose payloads are parameters has no storage until it is instantiated: it is
  written with a field per payload, or the compiler instantiates it before writing the IR. A `match` on a place binds by
  reference, because fields such as self-relative pointers are defined by their own address. `using` on a struct field has
  Jai's meaning everywhere: the field's names are promoted, the field stays nested, and a pointer converts to a pointer to its
  first `using` field.
- Parameter modes (`in`, `inout`, `out`, `move`, section 26) map to the IR ownership attributes (`borrow`, `mut`, `out`,
  `own`), so the ownership verifier runs on language functions and `fn.ir` alike.
- A language function is an IR `func.func`. Its symbol is its path (`std.array.withCapacity`); an overload gets a
  mangled suffix from its signature.
- **`@export`** gives it the symbol it is called by from outside (C, a linker, the host): `@export add :: fn(a: i32, b: i32) -> i32`
  is `@add`, and `@export("my_add") add :: ...` is `@my_add`. A generic function has a symbol per instance, so it can't be
  exported (E299: export a function with the types written that calls it); the argument is a string (E300); two functions
  exported as one symbol are an error. It works for `fn.ir` the same way (`@export add :: fn.ir(%a: i32, %b: i32) -> i32 { ... }`).
- **`@library` and `@import`**: a function of another library is declared with no body and its library named once:
  ```text
  libc :: @library("c")                         // a name the platform expands (`c` is libc / libSystem, `foo` libfoo.so / .dylib)
  ssl  :: @library("/opt/ssl/lib/libssl.so.3")  // or a path: anything with `/` or `.` is used as written (`.a`, `.o` are linked by the JIT)

  @import(libc, cc = .c)
  malloc :: fn(size: usize) -> Option(Ptr(u8))

  @import(libc, name = "free", cc = .c)         // `name`: its symbol there, when it differs from the declaration's
  release :: fn(p: Ptr(u8))
  ```
  `cc` is the calling convention, the language's own (`.dark`) when none is written; `.c` and a platform's named ones (`.sysv`,
  `.win64`, `.aapcs64`, `.stdcall`, ...) are the others. It lowers to a bodiless `func.func @malloc(...) attributes {lib = "c",
  cc = "c", symbol = "malloc"}`, which the VM resolves through `dlopen` and a native build links. Errors: a body (E301), a first
  argument that names no `@library` (E302), other arguments than `name = "..."` and `cc = .x` (or `.x` alone, E303), a library that isn't a
  string (E304), a generic function (E299). Two declarations of one symbol from one library are one function; from two
  libraries, or one `@pure` and one without `@pure`, an error naming both (in the program or in what runs at compile time). A relative path is relative to the working directory.
- **`@import` and `@export` blocks**: an attribute before `{ }` among a module's declarations is every function's in it, so
  what they share is written once:
  ```text
  @import(libc, cc = .c) {
      strlen :: fn(s: Ptr(u8)) -> usize

      @import(name = "free")                    // adds to the block's library and `cc`
      release :: fn(p: Ptr(u8))
  }

  @export(cc = .c) {
      add :: fn(a: i32, b: i32) -> i32 = a + b

      @export("dk_sub")                         // its own symbol, the block's `cc`
      sub :: fn(a: i32, b: i32) -> i32 = a - b
  }
  ```
  The block is not a scope: its names are declared as if written outside it, and `#if` may be used inside. An `@import`
  block takes a library, `cc`, or both; an `@export` block takes `cc` or nothing. A symbol's name is written on its function.
  A convention may be written alone: `.c` is `cc = .c`, as in `@import(libc, .c)`, `@import(.c)` and `@export(.c)`.
  `naming = .snake`, on an `@import` or its block, makes a function with no `name` import its name in snake_case
  (`fdPwrite` is `fd_pwrite`, `getHTTPCode` is `get_http_code`; a digit stays with the word before it). Without it the
  symbol is the name as written.
  A function may give its own library, and may repeat the block's `cc` or set one the block leaves out, but not name a
  different one (E303, E315). The block takes that one attribute (`@private`, `@pure`, ... go on the functions), holds only
  functions, not both imports and exports, and is not written inside `extend` (E387).
- **`@pure`** marks a function, operator (`fn.op`, `fn.op.prefix`, `fn.op.postfix`, `fn.op.subscript`), or `@import` declaration as giving what its arguments alone decide (no observable external state read or written, no traps):
  ```text
  @pure
  @import(libm, cc = .c)
  sqrt :: fn(x: f64) -> f64
  ```
  A compile-time call is pure when everything it reaches is (section 3): no other library's function that isn't `@pure` and no
  mutable global; constants may be read. A pure call is run once for its arguments and the value is reused. Simple, provably
  terminating defined functions (no side effects, no traps, no mutable globals, acyclic CFG / bounded loops, non-recursive) are
  automatically inferred pure by DIL without needing `@pure`; use `@pure` on `@import` declarations, complex functions (loops,
  recursion), or whenever you want `verify-purity` to enforce purity as a contract (implies `@noexit`). The declaration lowers with
  `pure` in its attributes (`{lib = "m", cc = "c", symbol = "sqrt", pure}`).

### Compile-time-only types

Some types never exist at run time. The compiler infers which; a declaration may also say so.

- **The roots** are the compiler's opaque types whose binding (section 10) is compile time only: `Token`, `Ident`, `Code`,
  `Span`, `ShapeId`, `Builder` (`syntax.dk`) and the handles of `meta.dk` and `compiler.dk` (`Decl`, `Tag`, the event payloads,
  `Workspace`; `frontend-meta.md`). The binding table says which.
- **The `comptime` variant** makes a root of the type it declares: `struct.comptime`, `enum.comptime`, `union.comptime`.
  It is optional. Written on a type that holds no root, it keeps a type made only for compile-time code (a macro's state,
  a table a meta function builds) out of run-time code, even after a refactor; written on one that already holds a root,
  it states what the compiler infers anyway. It takes parameters (`struct.comptime($T: type)`) but no representation word:
  `struct.comptime(packed)` is an error, since the type has no target layout to describe.

  ```text
  MacroState :: struct.comptime {      // plain fields, still never at run time
      depth: u32,
      seen:  Vec(str),
  }
  ```
- **It spreads** to every type that holds one (a field, a payload, an element, a generic argument) and to every function
  that takes, returns or builds a value of such a type. A plain enum such as `Category` or `Mode` holds none, so it is an
  ordinary type and can be used at run time; `Kind` holds shapes, so it is compile time only.

A compile-time-only type:

1. Has no target layout: target `sizeOf`, runtime storage and FFI are errors. It does have a host layout in the VM, so
   comptime code constructs, matches and stores values normally.
2. Can't reach runtime code or an IR signature. Calling a function that takes, returns or builds one from runtime code
   is an error.

The error names the chain: which root, through which field or call, reaches which runtime function. It is orthogonal to the
binding itself: `Leaf` has a binding and is an ordinary type, `Code` has one and is a root, `Array` has one and holds a root
only when its element does.

## 5. Library base

All of it is stdlib code. The parts that touch memory live in the compiler tree and are written with `fn.ir`.

```text
builtin :: use @compiler(builtin)

UInt :: fn($N: usize, $Lanes: usize = 1) -> type = builtin.integer.make(N, Lanes, .unsigned)    // section 24
SInt :: fn($N: usize, $Lanes: usize = 1) -> type = builtin.integer.make(N, Lanes, .signed)
Mask :: fn($Lanes: usize = 1) -> type = builtin.mask.make(Lanes)
u8 :: UInt(8)   u32 :: UInt(32)   i32 :: SInt(32)   usize :: builtin.index.make(.unsigned)   // the IR's `index`

@repr(transparent)
Ptr   :: struct($T: type) { raw: !llvm.ptr }           // T is a phantom
Slice :: struct($T: type) { ptr: Ptr(T), len: usize }               // a view
Array :: struct($T: type) { ptr: Ptr(T), len: usize, cap: usize }   // owning, growable; lengths are `usize` everywhere
bool  :: Mask()                                                     // a one-lane mask: the IR's `i1`, what comparisons give
Optional :: enum($T: type) { none, some(T) }
```

- `uX` of any width is `UInt(X)`. Signedness lives in the language's operations, not in the IR type, so a `u8` is an
  `i8` in the IR.
- At compile time the allocator is the evaluated module's host arena, released as one unit when the module is done.
- The compiler knows no collection type. The generic library types the compiler must read (`Array`, `Optional`) carry
  compiler bindings in their definitions (section 10); the compiler knows their fields, never their behavior.

### Literals and sugar protocols

The compiler knows hook names, not types. A literal with an expected type calls that type's hook at compile time; the hooks
are traits, as Swift's `Expressible...` protocols, bound to the compiler with `@compiler(Literal.*)`. They are ordinary traits: a type
with the hook satisfies one structurally, and `extend T: FromStringLiteral` checks and documents it, so they need no `@explicit`:
```text
@compiler(Literal.int)
FromIntLiteral :: trait { fromInt :: fn(v: IntLit) -> Self }                 // IntLit: an arbitrary-precision comptime value

extend SInt($N, $K): FromIntLiteral {
    fromInt :: fn(v: IntLit) -> Self {
        check(v.fitsSigned(N), "{v} does not fit in {nameOf(Self)}")        // the error text is the library's
        return Self.splat(Self.Scalar.fromBits(v.toBits(N)))
    }
}

@compiler(Literal.string)
FromStringLiteral :: trait { fromString :: fn(bytes: Slice(u8)) -> Self }         // the bytes are an immortal view of read-only data
extend str: FromStringLiteral { fromString :: fn(bytes: Slice(u8)) -> Self = .{ bytes } }

@compiler(Literal.array)
FromArrayLiteral :: trait(Elem: type) { fromArray :: fn(elems: move FixedArray(Elem, $N)) -> Self }
extend Vec($T): FromArrayLiteral(T) { fromArray :: fn(elems: move FixedArray(T, $N)) -> Self { ... } }

@compiler(Literal.none)
FromNoneLiteral :: trait { fromNone :: fn() -> Self }
extend Option($T): FromNoneLiteral { fromNone :: fn() -> Self { return none } }

@compiler(Literal.block)
FromBlock :: trait { fromBlock :: fn(block: Code) -> Code }                  // compile time: the block as written -> what it means
```

**Block literals.** A block `{ ... }` written where the expected type has a `fromBlock` hook (most often a trailing block, section 41) is not
checked as a block: the hook receives it as `Code` at compile time, before anything checks it, and the code it returns is checked in its
place. This is Swift's result builders as a library protocol, chosen by the expected type like every other literal:

```text
// a UI library: a block of views is a tuple of views; `if` and `for` become views too
Content :: struct($V: type) { view: V }
extend Content($V): FromBlock {
    fromBlock :: fn(block: Code) -> Code {
        locals := Vec(Code).new()
        views := Vec(Code).new()
        for st in block.statements() {
            match st.form() {
                .expr(e)                => views.push(e),
                .decl(d)                => locals.push(d),             // `x := ...` stays a statement before the views
                .ifElse(c, then, other) => views.push(#code { Either.of(#insert(c), #insert(Self.fromBlock(then)), #insert(Self.fromBlock(other ?? #code {}))) }),
                .forIn(p, it, body)     => views.push(#code { ForEach(#insert(it)) { #insert(p) in #insert(Self.fromBlock(body)) } }),
                _                       => error("a view block holds views, `if`, `for` and local constants", at = st.span()),
            }
        }
        return #code { { #for l in #insert(locals) { #insert(l) } Content(view = TupleView((#for v in #insert(views) { #insert(v), }))) } }
    }
}
VStack :: fn(spacing: f32 = 8, content: Content($V)) -> Stack(V) = .{ spacing = spacing, content = content.view }

// use: the trailing block's expected type is `Content($V)`, so it is transformed; `spacing` is an ordinary run-time argument
VStack(spacing = gap) {
    Text("Count: {count}")
    if count > 10 { Text("That's a lot") }
}
```

- The hook is pure compile-time code (section 43), so its result is cached by the block's text and scopes, and an error it reports points at
  the statement it names.
- Hygiene is that of quotes (section 40): the user's statements keep their scopes, the hook's own names are fresh.
- A generic binder in the expected type (`Content($V)`) is solved from the checked result, after the transform (section 19, step 3).
- A block where the expected type has no hook is an ordinary block (or closure); with several candidate overloads the arguments decide
  first, and the block is transformed for the one chosen.
- There are protocols for floats, booleans, characters, and later dictionaries and string interpolation. The hooks are pure
  comptime functions, so they fold to constants and cost nothing at run time; a hook's `check` message is the error.
- The expected type picks the hook (`x: u8 = 300` calls `u8`'s). With no context, a default literal type declared in the
  stdlib applies (`@compiler(Literal.default.int) IntLiteralType :: i32`, `@compiler(Literal.default.string) StringLiteralType :: str`, `@compiler(Literal.default.bool) BoolLiteralType :: bool`
  (also the type a condition has), likewise float and array); the build script
  can change a default before the first file (frozen afterwards, like other grammar-affecting settings). A literal passed to
  a generic `$T` takes the default; two candidate types are an error asking for an annotation.
- **A whole number fits a float** when the float holds it exactly (Swift's rule, made exact): `x: f32 = 3`, `.{ x = 0, y = 0 }` for a
  `Vec2(f32)`, `1 + 1.5` (an `f64`), and in a generic body instantiated with a float. `16777217` is not an `f32` (E273: `f32` holds
  every whole number up to 2^24; `16777217.0` rounds). In constants the float's arithmetic applies: `Y: f64 : 7 / 2` is `3.5`.
- Other sugar expands to library protocols the same way: `x[i]` to an overload of the subscript operator `[]` (section 33), `for x in c` to an iterator
  protocol (`iter` gives a view-type iterator whose `next` returns `Option(in T)`), `a..b` to range operators, `"a {x}"` to an
  interpolation protocol.
- **No type sugar.** A type is written by its name: `Option(T)`, `Result(T, E)`, `Slice(T)`, `Vec(T)` (growable), `FixedArray(T, N)`,
  `Tensor(T, [2, 3])`, `Map(K, V)`, `Ptr(T)`, `Dyn(Tr)`. A type is an expression, so the parser has no type grammar of its own and no sugar
  node. The one written form left is `some Tr` in a result type (section 20). `A | B` and `A & B` between types or traits are ordinary
  operators on type values (section 19). The types the compiler must know are reached through their bindings (`@compiler(Option)`,
  `@compiler(Slice)`, `@compiler(Result)`, ...), so each stays ordinary library code that can be extended like any other.

## 6. Imports and directives

```text
use geom                                       by name: its public names unqualified (a glob); no syntax
c :: use geom                                  by name, qualified: c.Vec2; no syntax
Vec2 :: use geom.Vec2                          one item, unqualified; no syntax
use.syntax app.ctl                             activates a module's forms from this line to the end of the block; binds no names
use.syntax .syntax                             the same for a module of this package
tensor :: use.syntax lib.tensor                namespaced: its forms are written `tensor.for x in ...`, never unqualified
                                               a package on the trusted list (section 23) needs no import for its forms

@paste("conn.dark", as: .module)               by path: the file joins this module (own grammar, shared names)
@paste("parts/err.dark", as: .code)            splice the file's text here, parse in place
src  :: @paste("../enum.dk", as: .string)      the file's text as a comptime `str`
blob :: @paste("table.bin", as: .bytes)        the file's bytes as a Slice(u8)

api       :: @intrinsicsApi(5)                the root file of the stdlib's compiler tree declares exactly one
fn.syntax :: @fn.flavour(...)                  compiler tree only: declares a declaration flavour (section 11)
```

- There are no implicit imports, no prelude, no global export. The grammar at a point in a file is exactly the imports
  and definitions above that point (section 16): a `use` or `@paste` can appear anywhere an item or statement can, and
  a form or name is visible only below it, never above it (no hoisting). This is the one exception to "declarations
  are order-independent": other declarations of a unit resolve in the stage graph (section 17).
- **Syntax is opt-in, for security.** A form runs code at parse time, so it can change what the code around it means.
  A plain `use` brings names only. A package's forms are active in a file only if the package is on the build
  script's trusted list (section 23; the stdlib is on it by default, and it can be removed), or the file writes an
  explicit syntax import, `use.syntax app.ctl` (the variant `.syntax` of `use`, glued; `use .syntax` with a space is a
  plain import of the module `syntax`). An item import (`Vec2 :: use geom.Vec2`) never activates forms.
- **A syntax import blocks the parse.** The file's syntax imports are found by a scan of its tokens before it is parsed,
  and its parse waits until each imported module has reached `Grammar`; a plain `use` never waits. Two modules that
  import each other's syntax are a cycle, reported as one. The path names a module: `.name` in this package, or
  `package.name`; a module that doesn't exist is E254.
- **Namespaced syntax.** `tensor :: use.syntax lib.tensor` binds the module's forms to the name: they are written after
  it and a glued `.` (`tensor.for x in xs { }`), with the name and the `.` the form's first tokens, and are never active
  unqualified, so two libraries' `for` forms can be used side by side. Scoped as any import.
- Syntax activates a whole package's (or module's, see section 30) exported forms; there is no per-form selection (so a
  table cache key is a set of syntax imports).
- **Forms of one pattern are allowed** (the same category and items, capture names and `.glued` aside): a namespaced
  import reaches any of them. Where several are in force unqualified, the trusted libraries' win over an import's, and
  otherwise the first defined wins (the earlier import, or the earlier declaration of a file). A `@shadow` form wins
  over the ones before it.
- Everything an import brings is scoped to the file or block that wrote it. There is no re-export of any kind: an
  import is visible only inside its own file or block. A name is handed on with an ordinary public alias
  (`Array :: core.Array`); forms are never handed on, so each file imports the syntax it uses.
- A path in `use` starts with `self`, a declared dependency (section 15), or the stdlib. A dependency's entry file has
  a fixed name by convention (`module.dk`, placeholder). Name imports never block the parse; only the syntax imports do
  (section 16).
- `@paste` takes a constant path (relative to the file, never leaving the package) or a `Source` value, so generated
  text can be spliced (`@paste(gen.tables(), as: .code)`). It may call only builtins and functions of imported
  packages (the reach limit of form bodies). Modes:
  - `.module`: no value; the file is parsed as part of this module, lazily, and its names resolve in the stage graph.
  - `.code`: no value; the text is parsed in place under the current grammar and scoped like the surrounding code (a
    block-level paste pops at the block's end).
  - `.string`, `.bytes`: a comptime value; nothing is parsed; only the content hash joins the cache key.
- A mode that makes a value needs a left-hand name; a mode that doesn't must not have one. Both mismatches are errors
  that name the right form.
- A file has one role: `Member` (`.module` or `w.addDir`) or `Pasted` (`.code`). A conflict is an error naming both
  sites, independent of thread timing. A file nothing references is never parsed (a lazy unit). A `.code` file is
  never parsed on its own, so it needs no marker; the language server parses an unreferenced file ad hoc as a
  single-file module. Include cycles through `.code` are errors (found with the include stack); a `.module` cycle is
  fine.
- A form's expansion is resolved where the form is defined, so users import only the names they write.
- New stdlib forms carry `@since(N)`, so a unit on an older edition doesn't see them.
- Visibility: public by default, `@private` limits a name to its package, `@private(file)` to its file.
- `@` names are a fixed set owned by the compiler. An unknown or restricted attribute or directive is an error that
  lists the known ones. `@compiler`, `@fn.flavour` and `@intrinsicsApi` are accepted only in the compiler tree;
  `@paste` is open.

## 7. Functions and flavours

```text
f :: fn(a: i32, b: i32) -> i32 = a + b                          // an expression body, for one line
h :: fn(a: i32, b: i32) -> i32 {                                // a block body: statements, then `return` or a last expression
    s := a + b
    return s * 2
}

g :: fn.ir(%cap: usize, %x: $T, %ctx: Ptr(Context)) -> Vec(T) {   // language types; the existing IR text as the body
  %bytes = arith.muli %cap, %size : index
  %ptr   = func.call_indirect %alloc(%bytes) : (index) -> !llvm.ptr
  func.return %arr : Array
}

@compiler(Node.step)
step :: fn(n: Code) -> Code                                    // a builtin: no body, the attribute is the implementation
```

- **A block body gives its result only by `return`.** A trailing expression is not one. A plain function with a result that can
  reach the end of its block is an error (E349); what never gets there is fine: `return` on every path, a call that gives `never`
  (`panic`), `for { }` or `while true` with no `break`. Inline IR and code a macro wrote are taken at their word.
- **An expression body** is `= expr` after the signature, as in Kotlin: `len :: fn(self) -> usize = self.bytes.len`. It is the body
  `{ return expr }` and nothing more, so it is for one line; anything with statements is a block. The expression ends where a statement does
  (section 44); `where` comes before the `=` (`fn(a: $T) -> T where Numeric(T) = a + a`). It works for `fn` and `fn.op`; a form and an
  `fn.ir` keep their own bodies. In a type position (`f: fn() -> i32 = g`) the `=` is still the field's default, since a function type has no
  body. The stdlib writes one-line functions this way and keeps `return` in block bodies.
- `fn.ir` is open to everyone, like `unsafe`: the IR is a user-facing language here and the verifier and ownership
  passes run on it. An `fn.ir` writes the context it wants as its last parameter (`%ctx: Ptr(Context)`); a plain `fn` has it
  without writing it (section 26). Generic binders (`$T`) are written in the parameter list like any function's (section 19).
- **Modes are the IR's ownership.** A mode on an `fn.ir` parameter or result, or on any function's, becomes the attribute
  `verify-ownership` checks: `move` is `{own}`, `in` `{borrow}`, `inout` `{mut}`, `out` `{out}`. On a raw pointer a mode is what makes it
  tracked: `move Ptr(u8)` is an owned block (freed exactly once, never used after), and a bare `Ptr(u8)` stays untracked (section 27). A bodiless
  `@compiler` declaration carries its modes the same way: the system allocator's `sysAlloc(size: usize, align: usize) -> move Ptr(u8)` and
  `sysFree(p: move Ptr(u8), ...)` are implemented by the runtime and declared as plain functions with modes, so the IR enforces the ownership of every
  heap block wherever they are called.
- A language function is callable from IR (`func.call @withCapacity(%cap, %ctx)`) and an `fn.ir` function is callable
  from the language with a typed signature.
- A `fn` declaration may omit its body only if it has `@compiler`; otherwise it is an error. The builtins live in the
  compiler tree's `builtin` module (`builtin.node.step`, `builtin.parse.expr`, ...) as such declarations. A builtin
  may be named like a form's leading word (`for`): forms are active only where their module is imported, and the
  compiler tree files import only what they need.
- Flavours are declared in the compiler tree (section 11). The plain function is the family root,
  `fn :: @fn.flavour(...)`; `fn.syntax`, `fn.ir`, `fn.op`, and `fn.gpu` (section 52) are members of it, and a flavour is a path
  (`fn.op.prefix`, `fn.op.postfix` are sub-flavours of `fn.op`).
- **Value patterns in function parameters.** A function parameter may match a compile-time literal or enum variant directly in the
  signature (BEAM/Erlang-style): `f :: fn(a: i32, 3) -> i32`, `f :: fn(a: i32, "hello") -> str`, or
  `to :: fn(self, $T: type, .wrap) -> T`. Overloads with value patterns dispatch on the compile-time argument value and may return
  different types per overload (for example, `x.to(u8, .try) -> Result(u8, RangeError)` vs `x.to(u8, .wrap) -> u8`).
- **`@noexit`** promises that a function never terminates the process (no `exit`, no `abort`), and `@pure` implies it. The VM uses it to
  decide where code runs: a call into an external library that carries neither is run in a child process, so that it can't take the compiler
  or the test runner down with it; one that does runs in the compiler's own process. It says nothing about returning: a function that never
  returns says so with the result type `never`.

## 8. Inline IR

```text
total := #ir(%p = &count) -> index {      // explicit bindings: addresses, expressions
    %r = arith.muli %len, %k : index      // len and k captured automatically: by value, read-only
    scf.yield %r : index                  // the single exit
}
```

- `#ir` is an ordinary stdlib form, not a compiler directive (`core/syntax.dk`). A binding gives the IR a value
  (`%p = expr`), a type (`!T = type`, which the IR text names `T`) or an attribute (`#a = constant`, written `#a` in the
  IR where a constant has to be: `hint = #a`). An attribute is an integer, `bool`, float or `str` known while compiling,
  a `$` parameter included; an integer keeps its type, so `#a = 2i32` is `2 : i32`.
- **Attributes by default.** Ops of a snippet that take fast-math flags and write none get the build's (`--fast-math`);
  without the flag nothing is added. `..set` gives attributes the same way, from a named tuple or a struct known while
  compiling whose fields are `fastmath`, `overflowFlags`, `alignment`, `nontemporal` or `volatile_` (a `bool` field is a
  flag, there when true), over what the build says: `..(fastmath = "nsz")`. `#ir.strict` takes nothing from the build,
  for what looks for NaN or depends on the exact order of its ops. An op's own attribute always wins, and
  `math.isnan` and its like are never given fast-math flags. (`fn.ir` bodies are as written.)
  ```text
  @private irBind     :: fn.syntax(name: .ssa, =, v: .expr) { builtin.node.irBind(name, v) }
  @private irTypeBind :: fn.syntax(!, .glued, name: .iden, =, t: .type) { builtin.node.irTypeBind(name, t) }
  @private irAttrBind :: fn.syntax(#, .glued, name: .iden, =, v: .expr) { builtin.node.irAttrBind(name, v) }
  @private irBinds    :: fn.syntax("(", binds: .many(.oneOf(irBind, irTypeBind, irAttrBind), ","), ")") { binds }
  @private irResult   :: fn.syntax(->, t: .type) { t }
  irSnippet :: fn.syntax(#, .glued, ir, binds: .opt(irBinds), result: .opt(irResult), body: .irRegion) -> expr {
      builtin.node.irSnippet(binds, result, body)
  }
  ```
- **Lexing and parsing.** Both languages share one token kind and one buffer type. After an `fn.ir` or `#ir` header the
  lexer switches to the IR's rules for the `{ ... }` and back after its `}`, writing the IR's tokens into the file's
  buffer between a begin and an end token (`IrFnBegin`/`IrFnEnd`, `IrSnippetBegin`/`IrSnippetEnd`); `.irRegion` is that
  section, one `IrBody` node. Nothing parses it as IR until lowering: then DIL's parser reads it where it is (from its
  `{` to its `}`, no copy), and reports at its line in the `.dk` file. The header is the lexer's to recognize by spelling
  (the word `ir` glued after `fn.` or `#`); a header line that ends without a `{` (a bodiless `fn.ir`) opens nothing.
  `.ssa` is `%` and a glued name.
- **Capture.** A `%x` use with no definition in the snippet or in the explicit bindings is looked up among the visible
  language locals, parameters and module constants, and copied at entry. Functions and globals are `@name` symbols.
  Mutation, renames and expressions need an explicit binding, `%p = &x`. Host values can't be captured.
- **No shadowing.** Snippet definitions (results, block arguments), explicit bindings and visible variables share one
  flat namespace, and a clash is an error. It applies whether or not the variable is captured. The only allowed
  same-name binding is `%len = len`.
- **One entry and one exit.** A snippet may have several blocks but can't branch out and can't `func.return`.
- **Result type.** `-> T` is optional when the context gives one (an annotated variable, a return position, a known
  parameter or field type). With no expected type, or several overload candidates, it is required. The `scf.yield` type
  must equal the IR type that `T` maps to; because of `@repr(transparent)`, the context's language type decides the meaning.
- **Verification.** The snippet is inlined into the enclosing function and the normal checks (types, dominance,
  ownership) run on the whole function. Diagnostics point at the exact line inside the snippet.
- **Assuming ops need `unsafe`.** IR that states something the optimizer takes on trust (`llvm.intr.assume`, `llvm.unreachable`, `inbounds`,
  `nsw`, `nuw`, `exact`, `disjoint`, `nnan`, `ninf`, `assume_alignment`) is undefined behaviour when it is false. A `#ir` holding one is
  written in `unsafe { }` (`E294`), and an `fn.ir` holding one is `@unsafe` (`E377`). Other IR, raw loads and stores included, is not
  asked for it.
- **Symbols.** `@name` inside the IR region resolves through the language's scope and explicit imports to the mangled
  symbol.
- It is allowed in runtime and comptime code, and not in a `fn.syntax` body under the v1 body restriction.

## 9. `fn.syntax`

```text
@attr...
Name :: fn.syntax( item, item, ... ) [-> Category] { call-only body }

item  := ident ":" Kind          capture (an ident without a kind is an error)
       | "tok" [":" Kind]        exact token when the kind is omitted (`Item.kind` is none)
       | .glued                  no whitespace between the previous token and the next
Kind  := .leaf | SyntaxName | "tok" | .oneOf(k, ...) | .opt(k) | .many(k, sep) | .some(k, sep)
Leaf  := token iden literal string expr stmt block binder pat type item callBlock ssa irRegion
Category := stmt expr item type pat
```

- `-> Category` makes an entry form: it is the surface of a statement, expression, item, type or pattern, and it must
  start with a literal token. No `->` makes a sub-pattern, usable only as a kind. Operators are not supported yet.
- The kind position is an ordinary compile-time expression of type `Kind`. Naming an earlier `Syntax` constant means
  that sub-pattern. A form can't name itself or a later one in v1 (section 16): recursion goes through builtin kinds.
- `.glued` between two items means no whitespace between the previous token and the next one: `"#", .glued, "if"` matches `#if` and not
  `# if`. It sets `glued` on the item after it, and is not an item itself. Whitespace is otherwise ignored. It is a check on the next token's
  "space before" flag (the one section 22 reads for fixity), after that token matches, so it adds no step to the matcher. It is allowed in item
  position only. Two forms that differ only in this constraint have the same pattern: the first defined wins (section 6).
- In an item position, a word or an operator with no `: kind` after it is an exact token, and keeps the kind the lexer gave it (a keyword-like
  word, an operator), which is what highlighting and hover show: `fn.syntax(else, if, c: .expr, body: .block)`, `fn.syntax(->, t: .type)`.
  A token that would be read as part of the list itself is written as a string, which must lex as exactly one token: `,` `:` `.` and the
  brackets `( ) [ ] { }` (`"("`, `"["`, `"{"`, `"}"`). Plain strings never interpolate, so `"{"` needs no escaping. In a kind position (inside `.oneOf`, `.opt`, `.many`) a bare name is an expression, so a token there is
  always a string: `.oneOf("while", "until")`. A char literal (`'x'`) is never a token.
- A token item may be named: `how: .oneOf("while", "until")` captures which token matched.
- Captures reach the body as named parameters, in order, typed by their kind. Literal tokens carry no value and are
  not parameters.

| kind | capture type |
|---|---|
| `.iden` / `.token` / `"tok"` | `Ident` / `Token` / `Token` |
| `.literal`, `.string` | the literal value |
| other leaves, a sub-pattern | `Code` / that pattern's result |
| `.opt(k)` | `Option(T)` |
| `.many(k, sep)`, `.some(k, sep)` | `Vec(T)`, non-empty for `.some` |
| `.oneOf(a, b)` | a union of the members' types |

- The v1 body of a `fn.syntax` is `builtin` calls, calls to other forms, literals and capture names. Anything that
  calls another function is a general comptime body (section 13, tiers 2 and 3). A v1 body must be pure.
- Overload sets are formed by the matcher from shared leading literals and resolved by specificity (literal token,
  then `.iden` or `.literal`, then `.expr`). Forms of the same pattern are resolved by section 6's order: trusted
  first, then the first defined, unless one is `@shadow`.
  Calling a form from another form (`forIn(x, it, body)`) resolves by argument kinds, with literals skipped.

### Usage, generated from the items

A form's items are its documentation: a usage line is generated from them, so it can't say anything the grammar doesn't.

```text
for <p> in <it>, ... [with <opts>] { <body> }          for :: fn.syntax(for, clauses: .some(loopClause, ","), opts: .opt(loopWith), body: .block)
if <c> { <then> } [else if <c> { <body> }...] [else { <body> }]
```

| item | in the line |
|---|---|
| a token (`for`, `"{"`) | itself, styled by its role (a word as a keyword, a bracket as punctuation) |
| `.glued` | no space before the next token: `#if`, `for.parallel` |
| `name: .expr` (any leaf) | `<name>`: the capture's name, so a form names its captures for readers |
| `name: .block` | `{ <name> }` |
| `.opt(k)` / `.many(k, sep)` / `.some(k, sep)` | `[k]` / `[k sep ...]` / `k sep ...` |
| `.oneOf(...)` | `<name>` for leaves; `(a \| b)` for forms |
| a sub-pattern (`elseIf`) | its items inline (four levels deep at most) |

- **In a syntax error.** A form that fails after its leading tokens reports E253, "`for` expects `in` here, found `xs`", with its first
  token labelled ("in this `for`") and its usage as the `syntax:` help: the item that failed marked (and a `^` row under it, so it shows
  without color), then a row for each entry form that starts with the same tokens (`for`, `for { }`, `for.parallel`; three at most, then
  "and N more"). A line wider than the help box collapses the optional parts the error is not in to their names (`[<arms>...]`).
- **Hover, signature help, completion and docs** use the same line: hover on a form's word shows it, signature help marks the item being
  typed, a completion snippet has the `<name>`s as tab stops, and the docs generator prints it with each item's `///` comment.
- **Where the forms come from.** The trusted packages' (section 23: the stdlib by default), active in every other package with no
  import, and those of the modules a file imports with `use.syntax` (section 6), active from that line to the end of its block. The
  driver or the build program gives the packages and the trusted list; nothing is built into the compiler. A trusted package sees only
  the trusted packages before it, so the stdlib's own files import their forms: `use.syntax .syntax`. Each source of forms is a group
  the parser keeps active as a bit, so a candidate is skipped with one test.
- **The parser matches forms from the table** (not by hand): at a statement's or an operand's start the candidates are the entry forms
  whose first token is there (one index by the token's interned id, no hash); the one whose leading tokens all match and whose first
  capture can start wins (more leading tokens, then a token, a block, any other capture), with no backtracking. A token is matched by kind
  and interned id. A form's own bracket token (`"{"`) bounds what follows until its closer, and an expression capture outside such
  brackets is a head that a `{` ends. A `.many`/`.some` separator may be left out after an element ending in `}`, or before an element on a new line inside `{ }` (section 37). Errors come
  from the matcher: the item it was on is the one marked in the usage line. The table is read-only and shared, so files parse in parallel.
- **Forms are compiled.** When a form is added, its items become a flat program of small ops (a token, a leaf, a test of
  an optional part, a loop head, a choice of a `.oneOf`), with its sub-forms inlined and how each part starts flattened
  in advance; the parser runs it in one loop with explicit stacks (open nodes, brackets, loop positions), never
  recursing. A token or a word that no form starts with costs two bit tests and no call (a dense bit set by interned
  id).

## 10. The syntax data model, and compiler bindings

Compiler tree, language code. Flat: no pointers and no self-containing type. Nested repetition is not expressible,
because `Rep.of` is `RepOf` (an `Atom` or an `Alt`), and `Alt.of` is `Slice(Atom)`.

```text
Mode :: enum {
    @compiler(Mode.opt) opt,   @compiler(Mode.many) many,   @compiler(Mode.some) some,
}
Category :: enum {
    @compiler(Category.stmt) stmt,   @compiler(Category.expr) expr,   @compiler(Category.item) item,
    @compiler(Category.type) type,   @compiler(Category.pat) pat,
}
Leaf :: enum {
    @compiler(Parser.token)      token,       @compiler(Parser.iden)       iden,
    @compiler(Parser.literal)    literal,     @compiler(Parser.string)     string,
    @compiler(Parser.expr)       expr,        @compiler(Parser.stmt)       stmt,
    @compiler(Parser.block)      block,       @compiler(Parser.binder)     binder,
    @compiler(Parser.pat)        pat,         @compiler(Parser.type)       type,
    @compiler(Parser.item_decl)  item,        @compiler(Parser.call_block) callBlock,
    @compiler(Parser.ssa)        ssa,         @compiler(Parser.ir_region)  irRegion,
}
// the compiler's ids: opaque, so no fields; the binding gives each its layout (an integer) and copy, `==` and hash
@compiler(Token)   Token   :: struct.opaque    // one lexed token
@compiler(Ident)   Ident   :: struct.opaque    // an interned name
@compiler(Code)    Code    :: struct.opaque    // parsed syntax of any kind (section 40)
@compiler(Span)    Span    :: struct { file: str, line: NonZero(u32), col: NonZero(u32) }    // a source range
@compiler(ShapeId) ShapeId :: struct.opaque    // a declared sub-pattern, by name
@compiler(Builder) Builder :: struct.opaque    // what a form runs on its captures

Atom :: enum.comptime {
    @compiler(Kind.Atom.leaf) leaf(Leaf),   @compiler(Kind.Atom.shape) shape(ShapeId),   @compiler(Kind.Atom.token) exact(Token),
}
Alt  :: struct.comptime { @compiler(Kind.Alt.of) of: Slice(Atom) }                 // .oneOf(...)
RepOf :: enum.comptime { @compiler(Kind.RepOf.atom) atom(Atom),   @compiler(Kind.RepOf.alt) alt(Alt) }
Rep  :: struct.comptime {                                                          // .opt / .many / .some
    @compiler(Kind.Rep.of)   of: RepOf,
    @compiler(Kind.Rep.mode) mode: Mode,
    @compiler(Kind.Rep.sep)  sep: Option(Token),
}
Kind :: enum.comptime { @compiler(Kind.atom) atom(Atom),   @compiler(Kind.alt) alt(Alt),   @compiler(Kind.rep) rep(Rep) }

Name :: enum.comptime { @compiler(Name.ident) ident(Ident),   @compiler(Name.token) token(Token) }
Item :: struct.comptime { @compiler(Item.name) name: Name, @compiler(Item.kind) kind: Option(Kind) = .none, @compiler(Item.glued) glued: bool = false }   // none: the name is the exact token
Glue :: enum.comptime { @compiler(Glue.glued) glued }                               // `.glued` in an item list, see section 9

Signature :: struct.comptime { @compiler(Signature.items) items: Slice(Item), @compiler(Signature.result) result: Option(Category) }
Syntax :: struct.comptime($R: type) {                                              // entry forms are Syntax(Code)
    @compiler(Syntax.sig) sig: Signature, @compiler(Syntax.build) build: Builder,
}
Flavour :: struct { ... }                                                 // attrs, items, result, body (section 11)
```

(The registry paths above are placeholders; the shape of the declarations is the point.)

- A public `Syntax` constant with a result category registers when its module is imported. A comptime script can also
  build and register `Syntax` values; the registering module is fully evaluated before any importer is parsed.
- `build` receives the captures and returns a `Code` (a sub-pattern may return any compile-time-only value, which is why `Syntax`
  is generic in its result).
- `fn.syntax` is sugar for a `Syntax` value:
  ```text
  forIn :: Syntax(Code).{
      sig = .{ result = .stmt, items = [
          .{ name = "for" },
          .{ name = x,    kind = .binder },
          .{ name = "in" },
          .{ name = it,   kind = .expr },
          .{ name = s,    kind = .opt(Step) },
          .{ name = body, kind = .block } ] },
      build = fn(x: Code, it: Code, s: Option(Code), body: Code) -> Code { builtin.node.for(x, it, body, step = s) },
  }
  ```
- Helper constructors (`Alt.oneOf`, `Rep.opt`, `Rep.many`, `Rep.some`) are static functions found by the leading dot.
  Sub-pattern atoms are `ShapeId`s: naming a `Syntax` constant where an `Atom` is expected converts to its id.

### Compiler bindings (`@compiler`)

An `@compiler(Owner.member)` attribute binds a language member to a compiler entity, by an explicit path, and never by
name or position. It is accepted only in the compiler tree.

- It can go on an enum variant, a struct field, a union member, a bodiless `fn` (a builtin), and an opaque type
  (`@compiler(Code) Code :: struct.opaque`), which takes the compiler's type whole.
- **All or nothing.** If any member of a type has a path, every member must, and all paths of one type share one owner
  (the part before the last component), which is how the compiler type is identified.
- **Named unions.** A union type that crosses the boundary must be a named type with a path on each member. An
  anonymous union in a bound field is an error (hence `RepOf`).
- **Order and layout are free.** Discriminants and offsets are whatever the language declares; the compiler converts
  through a per-type translation table built when the stdlib loads (language offsets come from the IR's `layout`
  queries), cached by hash. `.dilm` stores language values, so a compiler refactor that reorders its internal enums does
  not invalidate cached data.
- **Cold path only.** Conversion happens when a `Syntax` value is registered, never while matching. Opaque ids
  (`Token`, `Ident`, `Code`, `Span`, `ShapeId`, `Builder`) cross as plain integers.
- **Checks once per load or cache miss:** every path resolves in the compiler's registry (with did-you-mean); the kind
  matches (variant on a variant, field on a field, function on a function); no two members map to the same entity
  unless marked as aliases; a field's language type is itself bound to that field's compiler type; compiler members
  with no mapping give a warning unless the compiler marks them internal.
- **Generic library types** (`Optional`, `Array`) are bound once in their definition and instantiated per type
  argument. The exact rule is a detail to settle (section 30).
- The compiler side is a registry built by a derive on Rust types and a macro for builtin functions. The same registry
  supplies `BuiltinId`s to the matcher's plans (section 13).

## 11. Flavour declarations (the prototype of `fn.syntax`)

```text
@private KindAnn   :: fn.syntax(":", k: .expr) { builtin.syntax.kindOf(k) }    // k is evaluated at comptime as a Kind
@private ItemPat   :: fn.syntax(name: .oneOf(.iden, .token), ann: .opt(KindAnn)) { builtin.syntax.item(name, ann) }
@private ResultAnn :: fn.syntax(->, c: .iden) { variantNamed(Category, c) }

fn.syntax :: @fn.flavour(
    attrs  = allow(private, inline, shadow, since(int), deprecated(string)),   // placeholder spelling
    items  = .many(ItemPat, ","),
    result = .opt(ResultAnn),
    body   = .callBlock,
)

@private IrParam :: fn.syntax(name: .ssa, ":", m: .opt(Mode), t: .type) { builtin.syntax.irParam(name, m, t) }   // Mode: in, inout, out, move

fn.ir :: @fn.flavour(
    attrs  = allow(private, inline, since(int), deprecated(string)),
    items  = .many(IrParam, ","),
    result = .opt(ResultAnn),
    body   = .irRegion,
)
```

- `NAME :: @fn.flavour(...)` states a flavour's four parts: the attributes it accepts, the item grammar of its parameter
  list, its result rule and its body kind. The name comes from the left side, so `fn.syntax` declares the member
  `syntax` of the `fn` family. A dotted name is a variant of a construct (section 3): a declaration flavour is declared in the compiler tree
  with `@fn.flavour`; a statement variant (`for.parallel`) is an ordinary `fn.syntax` form whose leading tokens are the glued `for`, `.`, `parallel`.
- A flavour is an ordinary constant of type `Flavour`, so tools and scripts can read how it is defined. A reflection
  call returns a form's `Signature` as a value; the docs generator and hover are functions over it.
- It is self-hosting. A small hand-written seed in the compiler reads the first `fn.syntax :: @fn.flavour(...)`; after
  the compiler module loads, the definition is read again through the language and compared with the seed.

## 12. Forms (examples)

```text
@private Step :: fn.syntax(step, n: .oneOf(.iden, .literal)) { builtin.node.step(n) }

forIn :: fn.syntax(for, x: .binder, in, it: .expr, s: .opt(Step), body: .block) -> stmt {
    builtin.node.for(x, it, body, step = s)
}

unless :: fn.syntax(unless, c: .expr, body: .block) -> stmt {
    builtin.node.if(builtin.node.not(c), body)
}

@private Arm :: fn.syntax(p: .pat, =>, e: .expr) { builtin.node.arm(p, e) }
`match` :: fn.syntax(match, s: .expr, "{", arms: .many(Arm, ","), "}") -> expr { builtin.node.match(s, arms) }

loopKw :: fn.syntax(loop, how: .oneOf("while", "until"), c: .expr, body: .block) -> stmt { ... }  // how = the matched Token
```

A user file and the optional build program:

```text
use std.core
use std.io

foreach :: fn.syntax(foreach, it: .expr, as, x: .binder, body: .block) -> stmt { forIn(x, it, body) }

main :: fn() {
    total := 0
    for i in range(0, 10) step 2 { total += i }
    foreach items as x { print(x) }
    unless total > 100 { print("small") }
}

// build.dark
build :: fn(w: Workspace) {
    std.build.default(w)
    w.setOpt(.speed)
}
```

## 13. Matching: data structures and speed

Matching is data (jump tables). Bodies are plans of native builtin calls, with the VM and JIT only for bodies that call
user-written comptime code.

### Tables

Each distinct import set gets one immutable table, cached by the hash of the set and shared (`Arc`), so parallel parsing
needs no locks. Each module stores its forms as a precompiled sub-table in `.dilm`: flat, position-independent arrays
(indices, never pointers), mapped in rather than deserialized. The stdlib's tables are built once at toolchain build.
The table above is the *imported* layer. The grammar at a point in a file is layers (section 16): the imported
tables, then a small mutable overlay of the file's own definitions. A lookup checks both; with an empty overlay it costs
one extra load.

- **First-token filter and root.** Every distinct literal word or symbol a table uses gets a dense table-local id; one
  global array maps interned id to local id. The bitset filter plus the root lookup is then one indexed read that
  yields "no rule" or the start node. The stdlib's leading words are pre-interned at the lowest ids. A leading token
  defined by two imported modules is merged lazily and cached under (import-set hash, token).
- **Inner nodes are small jump tables.** A node with one edge is a fall-through (compare one token id). Up to about
  four edges are scanned linearly. A node with many symbol edges has a table indexed by token kind (built only for such
  nodes). A node with many word edges is a sorted array searched by binary search. Capture and sub-pattern edges are
  entries in the same table, tried after the literal entries.
  ```text
  struct Node { edge_start: u32, edge_len: u16, flags: u8 /* speculative, accept */, accept: u32 }   // 16 B
  struct Edge { key: u32 /* 2-bit tag + 30-bit payload */, target: u32 }                              // 8 B
  ```
  Edge keys are a token id, a leaf, a sub-pattern, and the repetition structure from `Rep` (an alternative is several
  edges to one next node; `.opt` skips; `.many` and `.some` loop on the separator).
- **Order inside a node.** A literal matching the next token wins; capture edges are tried only if none does. Only
  nodes whose capture edges have overlapping FIRST sets are flagged speculative and use a checkpoint (the CST is
  append-only, so a checkpoint is a truncate).
- **Matcher.** A pushdown automaton with an explicit frame stack of `(node, continuation)` in scratch memory, so it
  never recurses and never tries rules one by one. Cost is O(items in the rule), independent of how many overloads
  share the leading token. Fragments call the shared parsers through a dense `[fn; LEAF_COUNT]` table.
- **Native analyses (at freeze).** Ambiguity at equal specificity, FIRST-set overlap (the speculative flags), left
  recursion in sub-patterns, cycles in calls between forms.
- **Diagnostics.** The expected set on a failed match is the failing node's outgoing edge keys.

### Bodies: three tiers

1. **Native call plan.** A body made only of `builtin` calls, calls to other forms, literals and capture names compiles
   at definition into a plan: a flat array of steps, each a builtin id plus where its arguments come from
   (`Cap(i)`, `Prev(j)`, `Lit(id)`). The matcher's accept action is `Accept(plan_id)`; executing it calls the Rust
   builtin functions directly through a static table indexed by `BuiltinId`, with arguments as a small plain-data enum.
   Calls to other forms are inlined into the caller's plan at definition (cycles are already errors), so a user form
   built on stdlib forms is still tier 1. Argument kinds are checked once against each builtin's declared signature;
   execution trusts the plan. A plan stores `BuiltinId`s (not pointers) so tables stay position-independent; ids come
   from the registry and are guarded by `@intrinsicsApi`.
2. **VM.** Any other body is an ordinary comptime function called through the mapped `Capture` data, and runs on the VM.
3. **JIT.** The existing counter-based promotion tiers a hot body up in the background and swaps the function pointer
   in, as for other tiered functions. Nothing is special for syntax.

- Bodies must be pure over their captures (no I/O; only the node-building API), enforced by the effect check (section 43). That keeps
  expansions deterministic and memoizable. A trap in a body aborts that expansion with a diagnostic at the use site
  naming the rule (the existing trap-and-abort model). The VM and JIT paths must agree, covered by syntax-body cases in
  the VM parity tests.

### Definition time

A `fn.syntax` whose kind expressions are constant leading-dot constructors and whose body is tier 1 folds natively into
its table entry without running the VM. Only a computed kind (a comptime script building `Syntax` values) evaluates on
the VM. A differential test runs the VM path over the same declarations and compares the tables.

### The compiler boundary

The compiler reads registered `Syntax` values through the `@compiler`-mapped types (section 10): a translation table
per type, built at load, converts tags and fields once at registration. The matcher writes captures as plain-data
entries into scratch memory; ids cross as integers.

### Performance plan

- Hot path at a form position: leading-word test, root read, a few small table steps, one indirect call per fragment
  into the shared expression parser, then a plan execution. This has the shape of a hand-written parse function.
- No allocation inside a match: captures and the frame stack live in reused scratch.
- Benchmark first, as the gate: hand-written `for`, `if` and `match` parses against the table matcher on a corpus of
  statement-heavy source. Target: within about 1.3x of hand-written. A slow reference matcher (rule by rule with
  backtracking) is used in property tests; the table matcher and the reference must agree on results and on errors.
- Deferred, only if the benchmark or a profile asks: op-run compression of single-edge chains in the table, and a JIT
  for the matcher (specializing a table, with a bail-out to the table matcher on failure so diagnostics stay
  identical, and no panics unwinding through generated frames). Not planned: generating Rust.
- Rejected alternatives for matching: trying rules in turn, a token-level DFA (fragment edges recurse), packrat,
  Earley or GLR.

## 14. Privilege and `builtin`

- **Two libraries, three builds** (Rust's `std`, `no_std` and `no_core`). `core` is the language's minimum: its forms
  (`if`, `for`, `match`), its types and their operators, and the compiler tree. `std` is the standard library on top
  (allocators, strings, printing, ...). The driver or the build program chooses: both (the default), `core` only (no
  stdlib, for kernels, firmware, a runtime of one's own), or neither (a bare build: no forms and no types but the IR's,
  which is how a `core` is written; everything comes from `use.syntax` and `use`). Both libraries are on the trusted
  list, `core` first, so `std` sees `core`'s forms and every other package sees both. Opting out of the bundled ones
  means supplying others in their place.
- **What is where** (`crates/frontend/src/stdlib/core`, `.../std`; core never imports std, std imports core by name:
  `use core.base`):

  | `core` | `std` |
  |---|---|
  | `syntax` (the forms and the syntax data model), `base` (type builders), `ops`, `literal`, `str` (the text view), `option`, `range`, `array` (`FixedArray`), `ptr` (`Ptr`), `result`, `loop`, `loc`, `assert`, `reflection`, `fmt` (`Writer`, `Format`, `Display`, `Text`), the compiler tree (`compiler`, `meta`) | `allocator`, `context`, `any`, `string` (the owned `String`, a `String` from interpolated text, `InterpolationType`), `io` (`stdout`, `print`) |

  Without `std` there is no allocator, so nothing allocates implicitly: an interpolated string with run-time values
  lands in a `Text` parameter or a writer of the program's own, and a string literal is still a `str`.
- The `core` package's `compiler` module tree is the only place `builtin` exists and the only place `@compiler`,
  `@fn.flavour` and `@intrinsicsApi` are accepted. A user module named `compiler.dark` is an ordinary module: identity is
  the core package's canonical path, never a file name or a search order. A bare build has no `builtin`.
- `builtin` is the namespace of the bodiless `@compiler` functions (parsers, node constructors, syntax helpers, the
  number-type builders, `check`, registration). A file of that tree names it explicitly with
  `builtin :: use @compiler(builtin)`; it appears only as `builtin.X(...)` or in a kind reference, never as a value.
  `use @compiler(builtin)` anywhere else is an error.
- Target primitives are IR types and ops (`fn.ir`), not `builtin`.
- Compiler primitives, the complete list: the IR types and ops; the type builders `builtin.integer(N, lanes)`, `builtin.float(format, lanes)` and
  `builtin.mask(lanes)` (a lane count of 1 is the scalar IR type, never `vector<1xT>`); the compile-time-only types; every `@compiler`
  binding (types, variants, fields, builtin functions) and the registry behind them; enum reflection (`variantCount`,
  `variantIndex`, `variantNamed`); `shapeNamed` (identifier to `ShapeId`); `check(cond, message)` (one generic
  definition-time error code, with the text written in the language); registration; the matcher and table builder; the
  evaluator and module ordering.
- The root file of the tree declares `api :: @intrinsicsApi(N)`. A mismatch with the compiler is an error ("targets
  API 3, this compiler provides 5"). Precompiled units record the hash and API of the compiler module they were built
  against, plus the schema hash of the bound types they use, and loading a mismatching unit is an error.
- Users can write `fn.syntax` forms and use attributes, `fn.ir` and `#ir`. They can't use `@compiler`, call `builtin`,
  declare flavours, or add `Leaf` kinds (those need a builtin parser); a sub-pattern works as a user-defined kind.

## 15. Modules, ordering, the build program

- **Unit.** The compile unit is a *package*, declared by the build program with an entry file
  (`w.addPackage("app", entry: "main.dark")`). Its files are the entry plus the files it adds with
  `@paste(..., as: .module)` (or a directory added with `w.addDir`), parsed lazily as they are reached; the
  directories below a package are not units. Files of one module share names with no `use`.
- **Cycles.** Name imports and `.module` loads may form cycles inside a unit (as modules in a Rust crate may): they
  resolve in the stage graph and never block the parse. Semantic cycles (a type containing itself by value, a constant
  depending on itself) are errors, reported from the wait-for graph. A cycle along a *syntax* edge is an error,
  because a syntax import blocks the parse; so is a form body that waits on a function whose module waits on that
  form's grammar. Between units the graph is a strict DAG: a cycle of units is an error naming the packages.
- **Versions.** One version of a package per build.
- **Syntax providers.** A module that exports syntax is parsed (and its forms registered) before the importing parse
  passes the `use`. The importer reaches the `use`, then claims the target and parses it inline, or pauses until it
  is done (section 17). Independent packages run in parallel. A file can use syntax it defines itself, below the
  definition (section 16).
- **Cache keys.** A unit is cached by its source hash (exactly the files reached, in order), the interface hashes of
  its dependencies (public names, signatures, types and exported forms) and the compiler version. A change that
  leaves a package's interface hash unchanged does not rebuild its importers.
- `build.dk` with `build :: fn(w: Workspace)`; without it the toolchain's default build program runs. The default
  is written in the language, ships with the toolchain, and is callable as `std.build.default(w)` for composition.
- **Built so far** (`dark build`, `dark run [name] [-- args]`). The build is a Dark program. The toolchain's
  `default/build.dk` holds the command line (`std.cli`: `--release`, `-D NAME=VALUE`, `-l`, `--target`, safety and
  fast-math switches, `--help`), the default `build`, and the making and running. A project's `build.dk` declares
  `build :: fn(w: inout Workspace)`, which is run in place of the default one; with a `main` of its own it is the whole
  program. They have `dark` compile and run through the functions of `std.core.build`, which `dark` registers in the VM
  the program runs on. `std.build.Workspace` has `package(name, path, entry)` (one package), `executable(name, entry)`,
  `define`, `link`, `defaultRun`, `isRelease` and `option(name)` (a `-D`); outputs go to `build/<target>/<mode>/`. Not
  built: the `Workspace` of `core.compiler` (`w.build()`, meta functions, commands), dependencies, permissions.
- Two phases. Phase 1 compiles and runs the build program with the bundled stdlib. Phase 2 compiles the project with
  the resulting configuration (`w.libs(.std)`, `.core` or `.none` picks the libraries of section 14, `Libs` in
  `core/compiler.dk`; the driver's `--lib std|core|none` does the same without a build program). Settings that change the grammar (the libraries, the edition) must be set before
  the first `addFile`; later they are frozen and setting one is an error.
- Only the root `build.dk` configures the build. A library may also carry a setup file (below), which configures that
  library and nothing else. There is no manifest: packages and dependencies are declared in the language
  (`geom := w.dependency("geom", .{ simd = true })`, `w.package("app", entry = "main.dk", deps = [geom])`). The first
  segment of a `use` path is a name bound that way. The resolved table (name, directory, hash, dependencies) is the one
  data artifact between the build program and the compiler, read through the usual `@compiler` binding. A generated
  lockfile is possible; whether hashes are inline or locked is open. Generated text can be added without a file:
  `w.addSource(name, text)`.
- **Where a library comes from: git or a local path** (no central registry for now). The root build script names them,
  and a library lists its own in `package.dk`, a literal list read without running the file, as its permissions are:

```text
// build.dk
zlib := w.dependency("zlib", git = "https://github.com/acme/zlib-dk", tag = "v1.3")     // or branch = , commit =
json := w.dependency("json", path = "../json")

// a library's package.dk
dependencies :: [
    .git("zlib", "https://github.com/acme/zlib-dk", tag = "v1.3"),
]
```

  - **The root has the last word:** a `w.dependency` of the same name replaces what a library asked for (a fork, a
    local copy).
  - **One version per library.** Two libraries that ask for different commits of one name stop the build until the root
    names one. Without a registry there are no version ranges to resolve.
  - **The toolchain fetches, not build code,** so fetching needs no `net` permission and nothing from a repository runs
    while it is fetched, git hooks included.
  - **A git library may not name a path outside its own repository.**
  - A `use` path's first segment must be a declared dependency (of the root, or of the library that writes the `use`).
    A library is fetched when a `use` first reaches it.
- **Pinning.** The build writes a lock: name, source, exact commit and content hash of each git library. Later builds use
  those until `dark update`; a tag that has moved is reported, not followed. A local path is not pinned and is rebuilt
  when its files change. The lock is `dark.lock` at the project root, meant to be committed: pinning and auditing both
  rest on it.
- **The setup file, `package.dk`** (the name may still change). When a library's folder has one, the build reads its
  permissions, then runs its `setup` once per target, before any other file of the library is parsed. When it has none,
  the folder's `.dk` files are included, as by a setup of `p.addDir(".")`, and the library asks for no permission.
  `package.dk` itself is not one of the library's sources.

```text
// deps/zlib/package.dk
permissions :: [.fsRead("include/**"), .native]          // section 23; read without running any of this file

Options :: struct { shared: bool = false }

setup :: fn(p: Package, o: Options) {
    p.addDir("src")
    p.link("z")
    if p.target().os == .windows { p.define("ZLIB_DLL", o.shared) }
}
```

- **`Package` is a limited handle**, not the `Workspace`: it adds the library's own files and generated source, links
  libraries, defines the library's own constants and reads the target and mode. It cannot set build options, attach meta
  functions to other packages, add dependencies to them or stop the build. Only the root build script chooses a
  library's `Options`, so two dependents cannot ask for different ones.
- **Backend and link settings.** `w.set` takes typed settings, with raw strings only as the way out; `w.target(name,
  .{...})` overrides them for one target. Every setting is part of the configuration hash, and `build.info()` reports the
  backend, CPU and features so a library can choose its code (it cannot change them). Names are placeholders:

```text
w.set(.{
    opt = .speed,
    lto = .thin,                                  // .none, .thin, .full
    cpu = "x86-64-v3",
    features = ["+avx2"],
    llvm = .{ args = ["-inline-threshold=400"] },
    link = .{ linker = "lld", libs = ["z"], frameworks = ["Metal"], searchPaths = ["vendor/lib"], args = [] },
    gpu = [.metal(.{ version = "3.1" }), .ptx(.{ arch = "sm_80" })],     // each backend has its own settings
})
```

- A library asks for **named** things through `Package`: `p.link("z")`, a framework, a search path inside its own
  folder. **Raw** compiler or linker flags (`p.llvmArgs([...])`, `p.linkArgs([...])`) need the `rawFlags` permission
  (section 23).
- LLVM options belong to the whole process: workspaces that ask for different ones are compiled in separate processes,
  or refused.
- **Commands.** Some `dark` commands are the toolchain's and the rest come from the build program:
  - Built in: `build`, `run`, `update`, `audit`, `fmt`. `update`, `audit` and `fmt` run no project code, so a project
    can be audited before it is trusted. Their names are reserved.
  - `test` and `doc` come from the default build program's parts (below), so a `build.dk` may leave them out or
    replace them.
  - The root adds its own, and **a library may offer commands that the root turns on**. No dependency adds one by
    itself, so none can quietly take over `dark test`.

```text
build :: fn(w: Workspace) {
    app := w.package("app", entry = "main.dk")
    protoc := w.dependency("protoc", git = "https://github.com/acme/protoc-dk", tag = "v2")

    w.use(protoc.commands)                                   // the library's commands, by name

    w.command("deploy", doc = "Build for release and upload", fn(c: Command) {
        result := c.build(.{ mode = .release })
        if result.ok() { upload(result.executable("app").path) }
    })
}
```

  - A library's command runs under that library's grants (section 23), with its `Command` handle: it reads its
    arguments and builds the workspace as the root configured it, and changes no option. Two commands of one name are
    an error that the root settles. Names are placeholders.
- **C and C++ sources.** Headers are imported where they are used (`z :: use @c("zlib.h", strip = ["z_"])`, built
  today); what has to be found, compiled and linked belongs to the package, so a source file holds no paths:

```text
// deps/zlib/package.dk
setup :: fn(p: Package, o: Options) {
    z := p.cLibrary("z", sources = ["vendor/*.c"], include = ["vendor"], defines = ["HAVE_UNISTD_H"])
    p.link(z)                                            // the headers of `z` are now found by `use @c`
}

// a system library instead
p.link(.system("z", pkgConfig = "zlib"))
```

  - `use @c` is the binding generator: there is no separate step, and nothing to write out with `w.addSource`.
  - **The toolchain compiles** the sources with its own clang (the root can name another, `w.set(.{ cc = ... })`), and
    runs `pkg-config`, so a library needs no `process` permission. Extra compiler flags are `rawFlags` (section 23).
  - A package finds headers in its own folder, its libraries and the system, not elsewhere.
  - **For the target:** headers are read and sources compiled for the build's target, with that target's SDK
    (`w.target(name, .{ sysroot = ... })`).
  - Native code a package compiles or links runs in the program, which is not sandboxed. `dark audit` lists each
    package's C sources and libraries.
  - Results are cached in the build directory, by the preprocessed text and the flags.
  - **Not imported yet** (each has no binding today): variadic functions and `extern` variables; bit-field structs are
    opaque bytes; function-pointer fields are `Ptr(u8)`; an inline function that fails to compile is left out without
    a reason.
- **The default build is made of parts, and nothing is added behind them.** What the build program does (as opposed to
  the toolchain) is in `std.build`, each part callable on its own. A project with no `build.dk` gets all of them. A
  `build.dk` gets only what it calls:

```text
build :: fn(w: Workspace) {
    std.build.default(w)                        // all of it: the same as having no build.dk
}

build :: fn(w: Workspace) {                     // or choose, replace and add
    std.build.grants(w)                         // w.grantDeclared()
    std.build.packages(w)                       // the package in this folder, its outputs, `tests/`
    std.build.entry(w)                          // the forms of `main`: an `Init`, a returned error
    w.use(std.build.testCommand)                // `dark test`
    w.command("doc", fn(c: Command) { ... })    // your own `dark doc` instead of `std.build.docCommand`
}
```

  - A part that is not called is not there: no hidden commands, meta functions or grants. A command is replaced by not
    taking the default one and registering your own; two of one name are an error.
  - `std.build.default(w, except = [.doc])` takes all but what is named.
  - A plugin is an ordinary package: `w.use(its.plugin)` registers its meta functions and commands, the same way the
    default's parts are registered. Part names are placeholders.
- **Outputs.** A package is code; an output is what is made from it.

```text
build :: fn(w: Workspace) {
    app := w.package("app", path = "src")

    w.executable("server", app, entry = "server.dk")
    w.executable("migrate", app, entry = "tools/migrate.dk")
    w.library("core", app, kind = .shared, header = true)     // header: a C header of its `@export` functions

    w.defaultRun("server")
}
```

  - With no output declared, a package with a `main` makes one executable named after it, and one without makes a
    library.
  - Files go to `build/<target>/<mode>/<name>`, so another mode or target overwrites nothing; `w.outDir()` is that
    folder.
- **`dark run` compiles a native executable, then runs it**, in every mode. The JIT is used only when asked for
  (`dark run --jit`).
  - `dark run` runs the only executable or the `defaultRun` one; `dark run migrate` runs that one; with several and no
    default it lists their names.
  - Everything after `--` is the program's: `dark run server -- --port 80`.
  - `dark run script.dk` runs a single file with no `build.dk`.
  - An executable for another machine is built, not run.
- **Caching**, in layers, built in this order:
  1. **The whole build:** nothing changed, so `dark run` only runs.
  2. **Per package:** reused while its sources and its dependencies' interfaces (above) are unchanged. A package's
     result is a `.dilm` unit with its machine code.
  3. **Per function** (later): code generation is reused while a function's content hash is unchanged. Debug builds
     then emit many small objects and lose some cross-function optimization; release builds keep it.

  The key covers the sources, the dependencies' interfaces, the compiler version, the target, the settings and the
  granted permissions. Dependencies are cached in `~/.dark/cache`, shared by projects; a project's own packages in
  `build/cache`. A `setup` or a generator runs again when its code or a file it read changes; what it got over the
  network is reused until `dark update`; the result of a process is not cached unless the call names its input files.
  `dark build --why` says why something was built again. Every cached step has a test that changes each input and
  checks that it is rebuilt.
- **Tests** (`dark test`, added by the default build program):

```text
use std.testing.{ test }

#[test] addsTwo :: fn() { assertEq(add(1, 1), 2) }
#[test] reads :: fn() -> () ! IoError { _ = readConfig()? }        // an error return fails the test
#[test(.panics("empty"))] popsEmpty :: fn() { Vec(i64).new().pop().unwrap() }
#[test(.slow)] bigInput :: fn() { ... }
```

  - Tests sit beside the code or in a test folder, and are compiled only for `dark test`. Doctests run with them.
    Test-only dependencies are `w.testDependency(...)`; a dependency's own tests do not run.
  - **A block groups them.** `#[test] { ... }` at item level holds declarations (no statements). Every function in it with
    no parameters that returns nothing or a `Result` is a test, with no tag of its own; any other function is a helper.
    Its declarations are private to the file. A block has no name; a failure names file and line.

```text
#[test]
{
    empty :: fn() -> Vec(i64) = .new()      // a helper: it returns a value

    grows :: fn() { v := empty(); v.push(1); assertEq(v.len(), 1) }
}
```

  - **Test folders.** `tests/` by default; `w.tests(app, path = "integration", name = "slow")` adds another, run alone
    with `dark test --suite=slow`. **Visibility is off for the package under test:** its test files see private names
    (of a file too, qualified where two clash). Its dependencies' private names stay hidden. `public = true` on
    `w.tests` keeps a folder to the public API, to test it as a user would. `tests/common/` holds helpers, no tests.
  - **Each test runs in its own process**, in parallel: a panic or crash fails that test only, and no state carries over.
  - Compiled native, as `dark run`; `dark test --jit` adds the VM's memory and leak checks. `dark test parse` runs the
    tests whose name contains `parse`; `--skip-slow` leaves out `.slow`.
  - **Safety checks are always on** in a test run, in every mode, or `assert` would check nothing.
  - To begin with the runner is the toolchain's, over the tag index; it moves into the default build program as a meta
    function once those run. Not built yet: `std.testing`, `assertEq`.
- After configuring, the build program can keep running as the message-loop metaprogram (a coroutine on the VM with a
  message channel) from the earlier front-end design.
- The result is cached by the build program's source hash, the toolchain version, the command-line flags, and every
  file or environment variable it read. With no `build.dark` and unchanged inputs the VM does not run at all. The
  configuration hash feeds the table and parse cache keys.
- A user's own `build.dk` has full power, as in Jai. What other packages' code may do at compile and build time is
  declared by them and granted by it (section 23).

## 16. Single-pass grammar (no hoisting)

Syntax is built during the one CST pass. A definition is visible to the constructs after it, never before and not in
its own body.

### Layers and scopes

- The grammar at a point is a stack of layers: (1) the imported tables, immutable and shared; (2) imported deltas, one
  per syntax `use` seen so far (immutable, shared by reference, not copied); (3) the file-local overlay, a small mutable
  trie of this file's definitions.
- A `use` or a definition inside a block is scoped to the block. Each push records a mark; the block's end truncates the
  overlay and the delta list to the mark (O(1)).
- A lookup ORs the first-token bitsets of the layers. A matcher node id carries a 1-bit "overlay" flag. Overloads are the
  union over layers.
- Merging is lazy: a `use` only marks the merged table dirty; the merge happens at the next lookup that needs it, so a
  run of `use` lines costs one merge. The merged table is cached by the (unordered) set of imported delta hashes.
- Insert-time checks run against all layers: an identical pattern is an error unless `@shadow`; ambiguity at equal
  specificity is an error (names both). An overlay larger than a threshold (about 64 rules) may be compacted into jump-table
  form, only if a benchmark asks.

### Visibility and cycles

- A definition registers when its node finishes. Because a form can only mention shapes that already exist, user
  grammars have no cycles by construction. Self-reference is an error in v1; recursion goes through builtin kinds
  (`.expr`, `.block`, ...).
- Registration walks the contiguous node slice of the finished definition (post-order build, section 18), builds the
  items and the plan, and inserts into the overlay.
- A form body may call builtins, earlier forms (inlined) and items of imported modules. It may not call a function of
  the same file: those are not resolved until after the parse.

### Imports that bring syntax

- An explicit syntax import (`use.syntax`) can appear anywhere. When the parser reaches it, the grammar of the target
  must exist, so only these imports can block the parse: a scan of the file's tokens finds them before its parse, which
  waits for each target's `Grammar` (phase 3 waits before the parse; with resumable parsing it waits at the import). A
  plain `use` brings names only and never waits. The trusted packages' syntax files (found by the scan below) are
  parsed before any other file.
- At file registration, a lexer-level scan sets a per-file flag "exports syntax": the file has a top-level `fn.syntax`
  (there is no re-export, so nothing else counts). A false positive costs an unneeded wait and never a wrong parse.
- The stdlib grammar is prebuilt, so nothing waits on it. Each module's exported delta is cached by its content hash
  plus the hash of the grammar it was parsed under; on a hit an importer loads the delta and does not parse the module.
- Later optimization: a module marks its grammar published as soon as its last top-level definition has registered
  (the pre-scan count says when), so importers need not wait for the rest of its parse.

### Parallel parsing inside a file

- A token pre-scan marks grammar-changing points: `fn . syntax`, a syntax import of a package flagged as
  syntax-exporting, and an
  `@paste(..., as: .code)` whose target defines or imports syntax (a `.code` paste of plain text is an ordinary run,
  parsed as its own chunk under the grammar at that point; its CST is cached by text hash and that grammar's hash).
- A parallel run is a stretch with no such point. Chunks are cut only at item-entry tokens of the grammar in force at
  the start of the run, and each chunk gets that grammar.
- A grammar-changing item starts a sequential segment, because the grammar after it is not known until it finishes.
  Plain `use` of a non-syntax module does not split a run.
- Chunk results join by appending and shifting node ids and token indexes (post-order makes the join an append).

### Incremental parsing (language server)

Record an overlay hash at each item boundary. After an edit, re-parse from the first changed item, and reuse the old
subtrees of later items as soon as the overlay hash matches. An edit to a function body invalidates nothing after it.
An edit to a definition re-parses only until the grammar delta converges.

### Cache key

A CST is cached by the file content hash and the import-set hash. The file's own definitions follow from its content.

## 17. Tasks and the scheduler

One scheduler and one task protocol serve module parsing, entity resolution, lowering and metaprograms. A wait is a
pause on a key, and a stage finishing signals that key. The checker built on it (entities, the resumable walk over the
post-order tree, pending nodes, the stage gate, lowering) is in `frontend-arch.md`.

### Protocol

```text
Task state:  Created -> Ready -> Running -> Paused(Key) -> Ready ... -> Done | Failed | Cancelled
Task::resume(cx, why) -> Step          the first call is start
Step = Done | Pause(Key) | Yield | Fail
Cx:  advance(unit, stage), spawn(task), scratch arena, diagnostics
```

This is the one-shot coroutine of the async-lowering design; the scheduler is the policy and the task is the mechanism.

### Keys and stages

- A key is an interned id: `Stage(unit, stage)`, `Message(channel)` or `Idle`.
- Each unit has a monotone stage. Module: `Lexed`, `Grammar`, `Parsed`. Entity: `Parsed`, `Declared`, `Signature`,
  `Size`, `Body`, `Lowered`, `Runnable`.
- `wait(unit, stage)` returns at once if the unit already reached the stage. Otherwise the task is queued on the key;
  the check and the enqueue are atomic, so a wakeup is never lost.
- `advance(unit, stage)` wakes every waiter at or below that stage, in registration order (stable wake order).

### How the waits map

- A syntax `use` is `Pause(Stage(module, Grammar))`. If the target task is `Created`, the waiter claims it and runs it
  inline instead; if it is `Parsing` on another thread, the waiter pauses.
- A form body that needs an imported function waits on `Stage(entity, Runnable)`: a parse task can depend on lowering
  because the pipeline is one graph.
- A metaprogram is a VM coroutine behind an adapter that implements `Task`; its waits and message receives are pauses on
  keys. User metaprograms and compiler stages share the scheduler.

### Quiescence and errors

When the ready queue is empty and nothing runs: first the idle phase (default literals, idle messages to metaprograms);
if a task becomes ready, continue. Otherwise the paused tasks form the wait-for graph. A cycle in it is an import or
definition cycle error; a task waiting on a stage nothing will produce is an "unresolved" error. Both come from the same
graph, so there is no separate cycle detector. Before pausing, a task records its wait edge and fails at once if the
target already waits on it.

### Scheduling

- Work-stealing queues of task ids; tasks are small structs and their frames live in per-task slabs.
- A task many others wait on (a syntax provider) gets priority.
- Deterministic mode: one thread, FIFO by task id, for reproducible builds, tests and debugging; built first. Parallel
  mode may run in a different order, but results never depend on it, because grammar visibility follows source
  position and not timing.

## 18. The parser machine and the tree

### Machine

The parser is an explicit state machine, so a task can pause and resume without a Rust stack and without allocation on
the hot path. *(The target design. Phase 3 builds a recursive-descent parser for the core grammar, with forms matched
from the syntax files' table and expressions on the shared Pratt driver, and a nesting limit of 256; the machine comes
with syntax imports that pause a parse, phase 8.)*

```text
Frame { kind: u8, state: u8, aux: u16, node_mark: u32, a: u32, b: u32 }       // 16 B, 4 per cache line
```

- Kinds: `Item`, `Block`, `Paren`, `Args`, `Form` (matcher node and capture mark), `Expr` (operator-stack entry),
  `Type`. The pushdown matcher of section 13 is one frame kind on the same stack. The loop is
  `loop { match (top.kind, top.state) { ... } }`; list loops stay inside one state; each construct is a small
  `#[inline]` function per state.
- The running task uses a per-worker scratch (frame stack, capture stack, overlay marks), preallocated and reused. On
  `Pause`, the live frames (a few hundred bytes) are copied to a pooled slab owned by the task, and copied back on
  resume. Pauses are rare, so the copy is free in practice and the common path never allocates.
- Expressions use the Pratt driver the IR's parser shares (`dark_lang_common::pratt`): the language is its `Grammar`
  (operators, atoms, the line-end rule as its stop), the parser its `Host`. Operator tokens carry their spelling's
  interned id, and the operator table is keyed by it, so no operator is compared as a string.
- Depth limit: a frame-capacity check reports one error and never overflows the stack (replaces the DIL parser's
  nesting counter).
- Speculation: a checkpoint is `(frame depth, node len, capture len, token pos)`; rollback truncates all four.
- Error recovery: pop frames to the nearest `Item` or `Block` frame and skip to its sync tokens.
- Pause rule: production code pauses only in the import and wait states (no check elsewhere). A chaos mode forces a
  pause at every state boundary, in tests.

### Tree

- The tree is the CST the IR's parser uses too (`dark_lang_common::cst`): `Cst<NodeKind>`, built by `CstBuilder` in
  post-order directly (no event log, no second pass). A node id is its emission order, so a subtree is the contiguous id
  range ending at the node. Wrapping (a binary operator, a postfix chain) takes a mark before the operand and finishes
  the node around it.
  ```text
  CstNode { kind, children: Span, token: TokenSpan, data: Option<NonZeroU32> }
  ```
- A node's children are its tokens and its sub-nodes in source order, 4 bytes each (`PackedChild`: a token flag and an
  index). Every token is in the tree exactly once, so the printer and the language server walk the source through it;
  there is no separate AST. A construct keeps fixed slots: an absent part is a one-node `None`, and a repeated part
  (arguments, fields, arms) is the node's trailing sub-nodes, or a list node (`Params`) where something follows it.
  Leaves are a kind and a token.
- A form is one `Form` node whose data is its form (the dump prints the form's name: `if`, `ctIf`, `forParallel`): its tokens and one
  node per capture in source order, an absent `.opt` a `None`, a `.many`/`.some` a `List`. A body is an ordinary function body, and the parser
  reads only the two simple ones: one `builtin.node.X` call says what the node is, and a sub-form whose body is one capture (`elseEnd`)
  is that capture, its tokens joining the enclosing node. Any other body (several statements, other calls, `fn.ir`) is never read: the
  match is a node of the form, and a later phase runs the body on its captures.
- `NodeKind` is closed, from the `@compiler(Node.*)` registry, so plan steps and tree constructors share one list.
- Side tables (types, symbols, scopes) are dense vectors indexed by node id. Bottom-up analyses are a straight loop over
  the array; a function is a contiguous slice, so passes shard by function without copying; lowering to DIL is a linear
  walk.
- A capture used twice by a plan clones the subtree (a contiguous copy with an id shift), so each node keeps one
  answer in the side tables.
- Tokens keep the lexer's structure-of-arrays layout; identifiers carry their interned id from lexing, so the
  leading-word test is a bit test and never a re-hash.

### Benchmark gates (in order)

1. The explicit machine against a recursive parse on a statement-heavy file: within about 1.1x.
2. Post-order build against the DIL event-log builder: bytes per node and ns per token.
3. The matcher with only the imported layer, then with an overlay: the cost of a local definition.
4. The chaos-pause run: the CST must be byte-identical to the uninterrupted parse.

## 19. Generics

A generic function names its type parameters with `$T` binders in the parameter list. The IR has no header: it writes a
parameter where it is used, by position and bound (`!gen.t<0: number>`, `#gen.v<1>`; section 4).

```text
first :: fn(xs: Slice($T)) -> Option(T) { ... }                  // $T introduces T; later uses are plain T
zip   :: fn(a: FixedArray($T, $N), b: FixedArray($U, N)) -> FixedArray(Pair(T, U), N) { ... }
```

- **Binders.** `$` only marks the introduction: the first occurrence in the parameter list, left to right, which may
  be nested inside a type expression. The binder is in scope for the rest of the signature and the body. A second `$T`
  in one signature is an error ("`T` is already bound, write `T`"). `$` is not an identifier-start character (it may
  continue one, `a$b`), so `$T` lexes as `$` then `T` (section 2). A binder and a parameter with the same name are an
  error. `$T` alone is a type binder; a comptime value binder in a type takes its type from that type's declaration
  (`FixedArray($T, $N)`), and a standalone comptime value parameter is written `$N: UInt` *(placeholder: details)*.
- **Compile-time fields.** `$` on a struct field has the same meaning as on a parameter: its value is known at compile time. Whoever builds
  the value gives it as a literal, a constant or a binder, and a run-time value there is an error at the field; it is read without the `$`
  (`opts.unroll`). It needs no storage at run time, since its value is part of what is known about the value at compile time (Zig's `comptime`
  fields). Fields without `$` beside it are ordinary. `LoopOptions` (section 38) is the first user.
  ```text
  LoopOptions :: struct { $unroll: Option(u32) = .none, $vectorize: Option(u32) = .none }
  for i in 0..n with .{ unroll = 4 } { ... }
  ```
- **Generic types.** `$` binders in a type's own parentheses make it generic. It is sugar for a type function, which stays the general form
  for a body that computes something before giving a type (`UInt`, `Range`, `flags`):
  ```text
  Result :: enum($T: type, $E: type) { ok(T), err(E) }
  // is exactly
  Result :: fn($T: type, $E: type) -> type { return enum { ok(T), err(E) } }

  @repr(c) RelSlice :: struct($T: type) { off: i32, len: u32 }      // `@repr(c)` is the layout, `$T` a parameter
  ```
  It works for `struct`, `union` and `enum`. Attributes stay on the declaration (`@compiler(Result) Result :: enum(...) { ... }`), and the
  parameters are in scope in the fields and variants. Uses are calls, as before: `Result(Ast, ParseError)`, `extend Result($T, $E) { ... }`.
- **Defaults.** A type or value binder in a type's parameter list may have a default, which may use the binders before it:
  `Simd :: struct($T: type, $Lanes: Lanes = getTargetSimdLen(T), $Scalable = false) { ... }`. It is used when the argument is left out,
  and an argument given by name (`Simd(f32, Scalable = true)`) skips the ones before it that have defaults.
  - **Bare name.** When every parameter has a default, the type's name written alone is its default instance, wherever a type
    is written and as a call's receiver: with `Vec2 :: struct($T: type = f32)`, `a: Vec2`, `fn(p: Vec2)`, a field `at: Vec2`,
    `Vec2.{ x = 1, y = 2 }` and `Vec2.zero()` are all `Vec2(f32)`. Inference is asked for with holes: `b: Vec2(_) = .{ x = 1i32,
    y = 2i32 }` is `Vec2(i32)`. A generic with a parameter that has no default can't be written bare (E263, naming `Pair(_, _)`).
- **Naming a binder at the call.** `Name = value` anywhere in the argument list, where `Name` is a binder of that
  function: `make(T = i32)`. The same form sets an associated type in a trait or type application:
  `Iterator(Item = i32)`. Anonymous binders (below) have no name and can't be given this way.
- **Solving a call.** (1) Named binders are fixed first. (2) Arguments, left to right, unify with their parameter
  types. (3) If the result type still mentions an unbound binder, the expected type unifies with it: a typed
  variable (`a: i32 = make()`), a typed parameter, a function's declared result, a typed field. Unification is exact
  and structural (`Option(T)` against `Option(i32)` gives `T = i32`); no search for conversions. Literals default late (the existing
  rule). (4) A binder still unbound is an error naming it and the three fixes. A conflict between sources is an error
  at the mismatch. The checker's pending nodes already carry an expected type.
- **Bounds.** Both inline per-parameter `where` (`max :: fn(a: $T where Ordered(T), b: T) -> T`,
  `Arr :: struct($T: type where Copy(T), $N: usize where N > 0)`) and trailing `where`
  (`sum :: fn(xs: Slice($T)) -> T where Numeric(T) && Into(T, U) { ... }`) hold comptime boolean expressions over
  the binders. A trait is a comptime function (section 20), so a bound is an ordinary call. `:` always means "has type"
  (except `$T: Trait` / `$T: Predicate` shorthand on compile-time type parameters) and double `:` is never used for bounds.
- **Trait or predicate as a parameter bound (`some Tr`).** Runtime parameters distinguish concrete types (`x: Point`)
  from generic trait/predicate bounds (`a: some Numeric`, `w: inout some Writer`, `...xs: some Integer`) and dynamic
  dispatch (`w: Dyn(Writer)`). Bare traits or type predicates in a runtime parameter (`a: Numeric`) are rejected (`E332`,
  suggesting `some Numeric` or `Dyn(Numeric)`), and `some` on a concrete type (`x: some i32`) is rejected (`E333`).
  `a: some Numeric` desugars to an anonymous binder `a: $T0 where Numeric(T0)` monomorphized per caller type.
  On compile-time `$` parameters, `$T: Integer` / `$T: Trait` declares a bounded `type` parameter (caller passes a type,
  e.g. `NonZero(u32)`), while `$x: some Integer` declares a bounded compile-time value parameter (caller passes a value).
- **Bounds on values, and choices.** A `where` may read a `$` value (`fn($n: i64) where n > 0`); it is judged at each call, with
  the value given. `x == a | b` in a `where`, and a parameter `v: str | char`, offer a choice of values or types (section 35).
- **Combining traits.** `&` (both) and `|` (either) are ordinary overloaded operators on trait values, resolved by
  operand kinds after the parse: trait with trait gives a trait, type with type gives a union type, a mix is an error.
  `Key :: Numeric & Hashable` is a plain constant.
- **`.Type` and `.Info`.** Two members the compiler owns: `.Type` of every expression, `.Info` of every type. `.Type` is the type of the expression, in a type position and
  in a value position alike: `fn(a: Numeric, b: a.Type) -> a.Type` (`a.Type` is the type of `a`). In a type position it is evaluated without
  running anything and is limited to a path of names and fields in scope, so signatures elaborate left to right; `f().Type` is an error. It
  chains with associated types (`a.Type.Wide`). `.Info` is the record of a type (section 25), a read-only view (`-> in TypeInfo`): `T.Info`
  for a type `T`, and `a.Type.Info` for a value's (there is no `a.Info`: the type is named first), so `T.Info.size` and `a.Type.Info.name`. `Type` and `Info` can't be
  declared as a field, method, variant or associated name, unless written as a raw identifier (`` `Info` ``, section 2): `` x.`Info` `` is the user's
  member and `T.Info` is always the record. Fields, methods, functions and variants are camelCase and only associated and nested types are
  PascalCase, so the two reserved names can only clash with an associated or nested type.
- **Type functions.** A pure comptime function returning a type or a trait (`Array :: fn($T: type, $N: UInt) -> type`).
  A parameter type may use only earlier parameters; the checker evaluates a type function as soon as its arguments
  are known. A free type function in a signature is opaque at definition, so a body relying on its result is checked at
  instantiation; an associated type (section 20) is checked at definition.
- **One type per application.** A type function is pure, so its result is memoized and interned by (function, arguments): `A(i32)` written in
  two places is one type, and a value of it made in one function is accepted by another that names `A(i32)`.
- **Higher-kinded parameters, at compile time.** A type function is a compile-time value, so a generic can take one as a parameter, and its
  type is its kind: `fn($F: fn(type) -> type, xs: F(i32)) -> F(str) where Mappable(F)`, called as `mapAll(Array, nums, f)` or
  `mapAll(Optional, maybe, f)`. A type function can take and return type functions (`Twice :: fn($F: fn(type) -> type) -> fn(type) -> type`).
  A body that uses `F(i32)` is checked once against its bound when it has one (`Mappable(F)`), and per instance otherwise.
- **Generic functions as compile-time arguments.** `$g: Generic` takes a function that is still generic, instantiated inside at each use
  (`mapBoth :: fn($g: Generic, a: i32, b: str) -> (i32, str) = (g(a), g(b))`, called with `id`): rank-2 polymorphism, statically, with direct
  calls.
- **Only at compile time.** Every instance is monomorphized, and there is no run-time dictionary or trait record (section 20), so all of this
  is resolved while compiling: at run time the system is rank-1, and a type that varies at run time is a `dyn` view or an `Any`.
- **Baked if constant: `$$`.** A parameter written `$$n: u32` is baked when the caller passes a value known at compile time, and passed at run
  time otherwise: one declaration behaves as a compile-time parameter or an ordinary one, chosen per call by what is passed. It is C++'s
  `constexpr` behaviour per argument instead of per call: the constant arguments are folded in, the rest arrive at run time, and a call whose
  `$$` arguments are all constant folds completely.
  ```text
  pow :: fn(x: f64, $$n: u32) -> f64 { r := 1.0; for _ in 0..n { r *= x }; return r }
  pow(y, 3)        // an instance with n = 3: unrolled to y * y * y
  pow(y, k)        // the one run-time version
  ```
  Each distinct constant has one instance, cached by (function, value), and in the IR a baked call is a call of a value-parameter instance
  (`func.call @pow<3>`, `#gen.v`), so DIL or MLIR specializes it. Baking never changes meaning, so past a limit of instances per function
  (16, settable by the build program) further constants use the run-time version, and `--trace=meta` says so.
  *Built so far:* the choice per argument, the run-time version, and `#known(p)` below. An argument counts as known when it is written with
  literals, constants, `$` parameters and operators on them, or `#run`; a call, or a `$$` parameter passed on, goes at run time. The per-function
  instance limit is not enforced yet.
- **`#known(p)`** is a compile-time `bool` inside a function with a `$$p` parameter: `true` in a baked instance (where `p` is a constant),
  `false` in the run-time version. It lets the body differ, not only fold:
  ```text
  matches :: fn($$pattern: str, s: str) -> bool {
      #if #known(pattern) { m :: #run Regex.compile(pattern); return m.run(s) }      // compiled and checked while compiling
      else { return (Regex.compile(pattern) ?? return false).run(s) }               // parsed when it runs
  }
  ```
- **`bake`: arguments fixed once, a new function.** Jai's `#bake_arguments` is a library function here, since a still-generic function can be
  a compile-time argument: `bake :: fn($f: Generic, ...$fixed: Named) -> Function` returns `f` with the named parameters removed and their
  values baked. `square :: bake(pow, n = 2)` is a plain `fn(f64) -> f64` that captures nothing, so it is a function pointer, not a closure.
- **IR mapping.** Binders become header parameters in order of first appearance, with their bounds; `fn.ir` bodies
  take the same binders in their parameter list.

### Local bidirectional type inference (forward-only, O(n))

Type inference is strictly **local and linear-time** — there is no function-wide unification solver and no backtracking across overloads:

1. **Statement-boundary wall (no backward cross-statement flow).** Every statement (`x := ...`) must settle to a concrete type before the next statement starts. Writing `v := Box.empty(); v.put(3)` is intentionally rejected at `Box.empty()` — write `v: Box(i32) = Box.empty()` or `v := Box(i32).empty()`.
2. **Top-down expected-type propagation (`<= T`).** An expected type from `x: T = ...`, `return ...`, parameter types, struct fields, or ascriptions flows downward uniformly into:
   - **all generic functions and operators** whose return type depends on unbound generic parameters — whether via `$T` (`add(1, 2)`, `wrap(42)`, `makeNone()`, custom `2 +++ 3`) or dependent return types (`-> Base(a.Type)`, `x: i64 = 1 + 2 * 3`, `y: f32 = 1.5 + 2.5`, `a + (1 + 2)`), as well as static constructors on generic extensions (`b: Box(i64) = Box.empty()`), with no hardcoded operator list,
   - `if`/`else` and `match` branches (`o: Option(i64) = if c { .some(1) } else { .none }`, `d: Dyn(Shape) = if c { r } else { sq }`),
   - soft literals, `.{ ... }`, `.variant(...)`, closures, key paths, and `x.asDyn(...)`.
3. **Left-to-right argument & closure synthesis.** Inside a generic call (`apply(10i64, { |x| x + 1 })`, `opt.map({ |x| x + 1 }).map({ |y| y * 2 })`), earlier typed arguments and the receiver bind generic parameters first, seeding concrete parameter types into later untyped closures whose bodies then synthesize the output generic in a single pass.
4. **Within-expression sibling coalescing.** Unconstrained multi-element / multi-branch expressions coalesce soft siblings inside that single expression (`[1 + 2, 3i64]` -> `FixedArray(i64, 2)`, `if c { 1 } else { 2 }` -> `i32`, `if c { 1.0 } else { 2.0 }` -> `f64`).
5. **Universal `_` type placeholders.** Local annotations and ascriptions may write `_` in any type or const-argument slot (`Option(_)`, `Pair(_, i64)`, `FixedArray(i64, _)`, `KeyPath(Point, _)`, `Dyn(_)`, `e.(Option(_))`) to infer those arguments bidirectionally from the value.

## 20. Traits and extensions

### Traits are comptime functions that register requirements

```text
Bark :: fn.trait(r: Requires($T)) {            // `r` is where requirements are registered; $T is the subject
    r.method("bark", fn() -> str)              // a function with a receiver (the signature leaves it out)
    r.method("volume", fn() -> u8)
    r.field("name", str)                       // a required field
    r.assocType("Mood")                       // a required associated type
    r.op(==, fn(T) -> bool)                    // a required operator overload
    r.extends(Named)                           // another trait's requirements, merged in
    r.require(T.bits >= 8, "needs at least 8 bits")     // a comptime condition, with its reason
}

where Bark(T)                                  // a call supplies the subject; the context is made for it

Numeric :: trait {                             // sugar for the same thing; `Self` is the subject
    Wide: type                                 // associated type
    zero :: fn() -> Self                       // required function (no body)
    + :: fn.op(a: Self, b: Self) -> Self
}
```

- A trait is a comptime function of the flavour `fn.trait`. Its first parameter is the context `Requires($T)`, which
  carries the subject; further parameters follow (`Into :: fn.trait(r: Requires($T), U: type)`, called `Into(T, U)`).
  There is no return value: the context at the end of the body is the result, so there is no chaining and no `.end()`.
  `Name :: trait { ... }` is sugar that writes these calls: a declaration flavour like `struct` and `enum`, so a trait is
  declared with the same `Name :: flavour(...) { ... }` shape as everything else. The subject is implicit and is `Self` in the body, as in an
  `extend` (Swift's protocols); the parentheses hold only the extra parameters (`Add :: trait(Rhs: type = Self) { ... }`), an associated type
  or constant requirement is a bodiless `Output: type` or `Rank: usize` (implemented in `extend` with `Output :: ...` / `Rank :: ...`, or
  inferred automatically from witness methods when uniquely determined), and the traits it refines follow a `:`, as a Swift protocol inherits protocols (`Ord :: trait: Eq, Hash { ... }`;
  the builder form's `r.extends(Eq)`). A use still passes the subject first: `Numeric(T)`, `Add(T, Output = T)`, `Into(T, U)`.
- **Refinement.** A refining trait requires what the traits it refines require, and what any of them provides (a member with a
  body) answers a requirement. A bound `where Ord(T)` gives `Eq(T)` and `Hash(T)` too. A name after `:` that is no trait is
  E309; traits that refine each other are E312. `extend T: A, B { ... }` conforms to several at once.
- `method` takes a receiver and `function` is static (`fn` is a keyword). Slot order for `dyn` is registration order.
  `r.method(..., static: true)` keeps a member out of a vtable.
- **One body, two modes.** In *Check* mode (the subject is a concrete type) the registration calls look the member up in
  the type's member table and record any failure with its reason. In *Collect* mode (the subject is the opaque binder of
  a generic) they only record the requirement, and that list is what a generic body may use (checked at definition) and
  what a vtable is built from. Collection stops at the first step that needs a concrete subject (`for f in fieldsOf(T)`):
  what was registered before it is still known, the rest is checked at instantiation, and the result carries
  `complete = false`.
- Satisfaction is structural: a type satisfies a trait if it has the members with exactly the required signatures; an
  optional `extend T: Trait` declaration checks and documents it, and `@explicit` makes it mandatory (below). Trait functions
  must be pure (the effect check, section 43); that is what makes the results cacheable. Provided members are registered with `provide`
  (below).

### Trait sugar, provided members and conformance

```text
Shape :: trait {                                               // sugar for the builder form
    area :: fn(self) -> f64                                    // no body: required
    perimeter :: fn(self) -> f64
    describe :: fn(self) -> String { "area {self.area()}" }    // a body: provided, every satisfier gets it
}

extend Square: Shape {                                         // the checked declaration: write the members AND verify them
    area :: fn(self) -> f64 = self.side * self.side
    // perimeter missing: the error is at this block, listing everything missing, with a stub
}

Drop :: fn.trait(r: Requires($T)) {                            // satisfied by a function marked `@drop` (section 26), whatever its name
    r.hasDrop()
}
```

*Not built yet:* a member with a body is not inherited: calling it on a type that conforms without writing it says there is no such member. Share behaviour with
`extend $X where Shape(X) { ... }`.
- **A trait as a bound (built).** A trait or type predicate in a runtime parameter requires `some` (`a: some Integer`,
  `plus :: fn(a: some Add, b: a.Type) -> a.Type = a.add(b)`); bare `a: Add` is rejected (`E332`). A call's type
  satisfies it structurally: it has a member of each name the trait (and those it refines) requires. So one generic
  overload gives an operator to every satisfier, with no `impl`:
  `+ :: fn.op(a: some Add, b: a.Type) -> a.Type { return a.add(b) }`. An operator's overloads are the file's and every
  import's together, so declaring this `+` keeps the library's `+` for integers.
- **A call through the trait (built).** `Add.add(a, b)` calls the `add` the trait requires or provides, of `a`'s type, with
  every argument as written (Rust's `Add::add(a, b)`): it says which trait's member is meant when two traits share a name.
- **`Requires` and one representation (built).** `core/trait.dk` declares `Requires($T)` and its registration methods. Both forms
  are read into the same registrations (`types/traits.rs`): the sugar's members (no body: `r.method` with `self`, else
  `r.function`; a body: `r.provide`; `Wide: type`: `r.assocType`; `: A, B`: `r.extends`), and an `fn.trait` body run in collect
  mode, statement by statement (`r.method`, `r.function`, `r.field`, `r.op`, `r.assocType`, `r.extends`, `r.require`,
  `r.provide`). A statement that isn't a `Requires` call (a loop over fields) stops collection: the trait is not `complete`.
  One function assembles the header, flattened through refined traits. Check mode asks each of a type: members by name,
  fields by name and type, operator overloads, each `require` folded with the subject bound to it, associated types (a member
  of that name), and a `@drop` function for `r.hasDrop()`. A member's signature is compared: the receiver, the parameters
  after it and the result, with the subject bound to the type. Members count wherever they are written (any extension of
  the type the file sees). The same check decides a bound (`a: Tr`), a `where Tr(T)` at a call, and an `extend T: Tr` block
  (E310, checked at the extension's `Body` stage, when every header can be read).
- **Satisfaction is structural, and a declaration is the optional enforcement.** A type satisfies a trait if it has the
  members with the required signatures, so no declaration is needed and there is no ceremony; operators keep working (a `+`
  overload satisfies `Add`). `extend T: Trait { ... }` writes the members for a trait and checks them: the error is at the
  block and lists every missing requirement with a stub, so the trait is the checklist (the language server fills in
  stubs). A use-site error says what is missing and suggests the declaration.
- **`@explicit`** on a trait makes declaration mandatory: only an `extend T: Trait` satisfies it, and the orphan rule applies
  to that declaration (it lives in the trait's package or the type's). Use it for traits where accidental satisfaction is
  wrong: `Deref`, `View`, and `@unsafe` marker contracts (`Zeroable`, a thread-sharing marker). `Drop` doesn't need it: the `@drop` mark is the declaration.
- **Mode- and safety-polymorphic traits (built).** `core.trait` defines `Access :: enum { in, inout, move }` and `Safety :: enum { safe, unsafe }` so ordinary `trait(...)` declarations can parameterize over access mode and safety with zero `*Mut` / `Into*` / `Unsafe*` trait duplication. Trait methods accept conditional `@unsafe(cond)` (e.g. `@unsafe(safety == .unsafe)`), and bounds/queries accept `_` mode holes (`some Deref(_)`, `where Deref(P, _, .unsafe)`, `#if Index(T, _)`):
  ```text
  @explicit Deref    :: trait($mode: Access = .in, $safety: Safety = .safe) { Target: type; @unsafe(safety == .unsafe) deref :: fn(mode self) -> mode Self.Target }
  Index              :: trait($mode: Access = .in) { Elem: type; Rank: usize; index :: fn(mode self, ...[Self.Rank] i: usize) -> mode Self.Elem }
  @compiler(View)
  View               :: trait($Target: type, $mode: Access = .in) { asView :: fn(mode self) -> Target }
  Iterable           :: trait($mode: Access = .in) { Iter: type; iter :: fn(mode self) -> Self.Iter }
  ```
  A single `extend T: Index` or `extend T: View(Target)` can satisfy multiple modes either with one mode-polymorphic method
  (`fn($m self, ...) -> m Elem where m != .move`) or with separate overloads per receiver mode (`in self`, `inout self`,
  `move self`, e.g. for dirty tracking or distinct read/mut implementations), while a plain `in self` witness satisfies only `.in`.
- **Provided members** (a body in the sugar, `r.provide(name, function)` in the builder, the function written inside the
  trait body) attach to every satisfier, structural or declared, so a generic body bounded by the trait can always call
  them; they are visible where the trait's package is imported. A type's own member of the same name wins, and a same-name
  member with a different signature on a satisfying type is an error naming the conflict.
- **The builder form** (`fn.trait`, `Requires`) stays for requirements that are generated (a loop over fields, a condition),
  and the sugar is shorthand for it. A trait's body can also loop over the fields of the subject: collection then stops at
  that step and the result is not `complete` (so no `dyn`).
- **Operators are not linked to traits.** The stdlib ships `Add`, `Sub`, `Mul`, `Neg`, `Zero`, `Numeric`, `Eq`, `Ord` as
  ordinary builder traits (`r.op(+, (Rhs) -> Output)`, with `Output` an associated type filled in from the overload that
  is found); a `+` overload satisfies `Add` structurally, and a generic body with `where Add(T, Output = T)` type-checks `a +
  b` at definition. `@operator` carries only `name:` (for messages) and `base:` (for compound assignment).

Worked example, `Debug` (a provided default plus a generated requirement gives a "derive" with no extra feature):
```text
Debug :: trait { debug :: fn(self, w: inout Writer, f: Format) { debugFields(self, w, f) } }   // the default walks the fields

Debug :: fn.trait(r: Requires($T)) {                                                  // the generator form: a loop over fields
    for field in fieldsOf(T) { r.require(Debug(field.type), "field `{field.name}` must be Debug") }
    debug :: fn(self: T, w: inout Writer, f: Format) { debugFields(self, w, f) }
    r.provide("debug", debug)
}
debugFields :: fn(x: $T, w: inout Writer, f: Format) where Struct(T) {
    w.write(nameOf(T)); w.write(" { ")
    #for field in fieldsOf(T) { w.write(field.name); w.write(": "); x.(field).debug(&w, f); w.write(", ") }   // unrolled per type
    w.write("}")
}
extend i32: Debug { debug :: fn(self, w: inout Writer, f: Format) { ... } }                 // leaves are bound in fmt.dk (section 46)
extend Point: Debug { debug :: fn(self, w: inout Writer, f: Format) { ... } }               // an explicit one overrides the default
// every field has a `debug` (a pointer prints its address), so the default always applies; section 46 has the rest of printing
```
The recursive case (a type holding a box of itself) treats a cycle as satisfied while the check is in progress. At run time an
`Any` is printed by a separate walker over its type record (section 25).

### Member tables and the satisfaction cache

- Each interned type has a **member table**: its functions and operator overloads (by name and signature), associated
  types and constants, built from package declarations. Completion, hover and "did you mean" read it.
- Each (trait, type, visible-extension-set) result is memoized in a small per-type vector. The trait body runs once in
  Check mode (a lookup in the member table for each registration). Most files have one visible set, so most types
  have one entry. A failure keeps its missing members or reasons for diagnostics ("`f64` doesn't satisfy `Hashable`:
  missing `hash(f64) -> u64`; `hashBits` has a similar name").
- Entries are lazy and are invalidated by the interface hashes of the type's and the trait's packages. A package's
  cached interface holds the entries for its own types and its own extensions; others are computed on demand and
  cached by the build. The reverse query (which traits does `T` satisfy) runs only the traits in the current file's
  scope and caches the answer.

### Dynamic dispatch (`Dyn`, `Witness`, `FromDyn`, `DynDispatch`)

Dynamic dispatch is library-defined through three compiler-hooked traits (`core.dyn`), mirroring `FromInterpolation` (`core.fmt`) and `Requires` (`core.trait`): the compiler checks satisfaction and synthesizes a compile-time `Witness($T, $Tr)`, while the library or user controls the storage layout (fat pointer, C++-style single thin pointer, Swift-style inline buffer, or inline function pointer).

```text
// Default fat-pointer view in `core.dyn`: two words, zero heap allocation
Dyn :: struct($Tr: type) { @private data: Ptr(u8), @private vtable: Ptr(VTable(Tr)) }

area  :: fn(s: Dyn(Shape)) -> f64 = s.area()               // read-only borrowed view (`in`)
log   :: fn(w: inout Dyn(Writer), msg: str) = w.write(msg) // mutable borrowed view (`inout`)
area(circle)                                               // implicit coercion at call site (checks `Shape(Circle)`)
log(&buf, "hi")                                            // implicit coercion from mutable place
d := circle.asDyn(Shape)                                   // defaults to `@compiler(Dyn.default)` (`Dyn(Shape)`)
d2: Dyn(_) = circle.asDyn(Shape)                           // universal `_` type placeholder inferred as `Dyn(Shape)`
c: CustomDyn(_) = circle.asDyn(Shape)                      // infers `CustomDyn(Shape)` via universal `_` placeholder
c2: CustomDyn(Shape) = circle.asDyn()                      // infers both container and trait from expected type
c3 := circle.asDyn(CustomDyn(Shape))                       // explicit container type directly
```

- **Universal `_` type placeholders.** Any local annotation or ascription (`o: Option(_) = .some(42)`, `p: Pair(_, i64) = .{ first = true, second = 2 }`, `a: FixedArray(i64, _) = [1, 2, 3]`, `kp: KeyPath(Point, _) = \.x`, `d: Dyn(_) = r.asDyn(Shape)`, `e.(Option(_))`) may write `_` in type/const-arg slots to infer those parameters bidirectionally from the value.
- **Default container (`@compiler(Dyn.default)`).** `Dyn` itself is an ordinary library struct with no special compiler attribute; `DefaultDynType :: Dyn` carries `@compiler(Dyn.default)` (just like `Literal.default.string` / `Literal.default.int`) solely to supply the default container when `x.asDyn(Tr)` has no expected type from context.
- **Coercion from `Box(T)` and `Ptr(T)`.** Both `Box(T)` and `Ptr(T)` convert directly to `Dyn(Tr)` (via `.asDyn(Tr)` or implicit coercion at call sites where `Dyn(Tr)` is expected) whenever `T` satisfies `Tr`, borrowing the pointee's address directly with zero extra indirection or allocation.

- **Compile-time witness (`Witness($T, $Tr)`).** When concrete `T` satisfies `Tr`, the compiler passes a compile-time `Witness(T, Tr)` to the container's constructor, using typed key paths (section 47) rather than strings:
  - `w.vtable()` -> `Ptr(VTable(Tr))` (deduplicated constant vtable global for `(T, Tr)`)
  - `w.method(\.write)` -> erased function pointer `fn(Ptr(u8), ...)` (the thunk for one trait method)
  - `w.fieldOffset(\.name)` -> `usize` (byte offset of a required trait field inside `T`)
  - `w.size()`, `w.align()` -> `usize`
- **Custom storage containers (`FromDyn`, `FromDynOwned`, `DynDispatch`).**
  - `FromDyn($Tr)`: borrowed view constructor `@unsafe fromDyn :: fn(data: Ptr(u8), $w: Witness($T, Tr)) -> Self` (zero allocation; `in D` reads, `inout D` mutates).
  - `FromDynOwned($Tr)`: owning container constructor `fromDynOwned :: fn(value: move $T, $w: Witness(T, Tr)) -> Self` (enables C++-style single-pointer `ThinDyn(Tr)` or Swift-style inline-buffer `SmallDyn(Tr, 24)`).
  - `DynDispatch($Tr)`: `@unsafe dynData :: fn(self) -> Ptr(u8)` and `@unsafe dynVTable :: fn(self) -> Ptr(VTable(Tr))`. Any explicit method on the container (`extend FastWriter { write :: ... }`) takes priority over default vtable dispatch, allowing 1-method traits like `Writer` to store an inline function pointer with zero vtable indirection.
- **Complete trait & object safety.** `Dyn(Tr)` needs the *complete* requirement list of `Tr` (Collect mode), because a vtable is built from it. Included: `r.method` entries (without `$` binders, not returning `Self`, with no `Self` in non-receiver parameters) and `r.field` entries. Static members, generic methods, and `Self`-returning methods are rejected with an error naming the offending member.
- **`VTable(Tr)` layout.** Constant read-only global per `(concrete type, trait)` deduplicated by that pair: fixed header (`size: usize`, `align: usize`), followed by one `!llvm.ptr` thunk slot per trait method (with `Self` erased to `!llvm.ptr`), followed by one `usize` byte-offset slot per trait field (`r.field`). Lowered to `llvm.mlir.global constant` with `relocs` and `func.call_indirect` (`examples/dil/vtable.dil`), so JIT devirtualization turns calls on known concrete types into direct calls.

### Opaque results: `some Tr`

`some Tr` as a function's result type is one concrete type, chosen by the function's body, that callers can't name: they see only that it
satisfies `Tr`. It is the mirror of a generic parameter (the caller picks a `$T`; the body picks a `some`) and costs nothing at run time.

```text
card :: fn(title: String) -> some View = Text(title).padding().background(.surface)     // the type is Background(Padded(Text))
row  :: fn(x: $T) -> some View where Display(T) = HStack { Text("{x}") }               // one hidden type per instance
```

| | `some Tr` | `Dyn(Tr)` | `Any` |
|---|---|---|---|
| the type is known to | the compiler (only its name is hidden) | the program at run time | the program at run time |
| what can be called | everything `Tr` offers, directly | everything `Tr` offers, through the vtable | nothing until downcast (`a.get(T)`) |
| types behind it | one per function, or per generic instance | any, per value | any, per value |
| size | known: stored by value | behind a pointer | 16 bytes: a type record and a pointer |

- **One type per function.** Every return path must have the same type; two branches with different views are an error that suggests a
  wrapper (`Either`) or a builder block (section 5). A generic function has one hidden type per instance, which may mention its binders.
- **Opaque to the caller.** Two `some View` results are different types even when they hide the same one, and the caller can't name the
  hidden type, only its bound. The same function with the same generic arguments always gives the same type, so identity is stable (what a
  UI library's diffing keys on).
- **Stages.** The function's `Header` publishes the bound and a name for the hidden type (`card.Result`), so callers are checked against
  `Tr` and never wait for the body; the `Body` stage publishes the concrete type, and only what needs it waits: a size, a layout, an instance
  that inlines it (`frontend-arch.md`). The result type is still written: `some Tr` is a written type whose identity the body supplies.
- In a function's result (and function types), `some Tr` is an opaque return type whose concrete identity the body supplies. In a
  parameter (`a: some Tr`, `item: some Index`, `...xs: some Integer`), `some Tr` introduces an anonymous generic parameter bounded by
  the trait or predicate `Tr` (monomorphized per caller type), and its associated types and constants can be read via `item.Type.Member`
  in later parameter types, dependent variadic counts (`...[item.Type.Rank]`), and the return type. It is not used as a struct field or
  local variable type.
- At run time it is the concrete type: rank-1 (section 19), no boxing.

### `extend`

```text
extend Vec($T) where Numeric(T) {          // $T and the bound apply to every member
    Item :: T                                // associated type
    zero :: fn() -> Self { ... }             // static: Vec(T).zero()
    sum  :: fn(self) -> T { ... }            // `self`: first parameter, of type Self
}

extend Numeric { twice :: fn(self) -> Self { self + self } }    // blanket: extend $T where Numeric(T)
```

- `extend` is an entry form (it starts with a literal token). Inside the block `Self` is the extended type and a
  leading `self` is the first parameter; a function without `self` is static (`Type.f(...)`). Sibling members,
  associated types and `Self` are in scope unqualified. Members are type-scoped: they are not free functions at file
  scope.
- It may add functions, operator overloads (`fn.op`), associated types and constants. It may not add stored fields.
  `trait` bodies use the same member syntax, and shared behaviour goes in `extend $X where Trait(X) { ... }`.
- **Visibility.** An extension's members are visible in a file if its package is imported there (a `use`, qualified or
  not) or is the package of the type or of the trait. There is no re-export, so a transitive dependency's extensions
  are not visible. The import graph is a DAG, so the visible set is fixed before a file is analyzed, which keeps results
  independent of discovery order. Extensions are not syntax, so they are not gated by the trusted list. The same member
  and signature visible from two sources is an error at the use, naming both.
- **Witnesses.** A generic body resolves required operations through the witness chosen where it is instantiated, not
  through its own file's scope. Instantiations are keyed by (function, types, witness). The canonical witness comes from
  the type's package and the trait's package; an extension from another package makes a distinct instantiation, so
  two packages can't mix, say, key types with different `hash` witnesses (a clear type mismatch results).
- A member lowers to an ordinary IR function whose name carries the package id.
- Pending: receiver modes (own, borrow, mut) for `self` belong to the ownership design.

## 21. Calls (universal call syntax)

```text
add :: fn(a: i32, b: i32) -> i32 { ... }
b := a.add(4)          // the same call as add(a, 4)
d := a.add(4).add(2)   // chains left to right
```

- `x.f(args)` looks up, in order: a member of `x`'s type named `f` (a field holding a function value, or a type-level
  member), then functions named `f` whose first parameter accepts `x`, by normal overload resolution. A member always
  wins; when a function of the same name exists, a warning says "`f` is a field here; write `f(x, ...)`".
- The function lookup uses the same scope as a plain call (imported names and the file's own) plus the package of `x`'s
  type, so `a.add(4)` and `add(a, 4)` find the same function.
- It is ordinary member access followed by a call, so the CST is unchanged and stays lossless. The checker resolves it
  and records the callee; it lowers to a plain call with no runtime cost.
- It works on bound parameters: given `twice :: fn(a: Numeric) -> a.Type`, `a.twice()` finds it.
- `a.add` without a call is an error: a bound method is written `a.add(..)` (partial application, below).
- `4.add(1)` must lex as `4`, `.`, `add`: a fractional part needs a digit after the dot (section 2; a lexer test is
  pending).

### Arguments by name (Jai's)

```text
buffer :: fn(size: usize, align: Align = Align(3), zeroed: bool = false) -> move Option(Ptr(u8))

buffer(64)                                  // positional
buffer(64, zeroed = true)                   // align keeps its default
buffer(zeroed = true, size = 64)            // any order once named
buffer(align = Align(4), 64)                // a named argument may come first: 64 fills the first parameter not yet bound
context.allocator.alloc(size = n, align = Align.of(T))   // the receiver of `x.f(...)` is the first positional argument
```

- **Binding.** A named argument `name = value` binds the parameter called `name`, wherever it is in the list. The positional arguments then
  fill the parameters that are still unbound, left to right. What is left unbound takes its default; one without a default is an error that
  lists the missing names with their types.
- **Errors.** A name the function doesn't have (with a did-you-mean), a parameter bound twice (by name and by position, or two names), and a
  positional argument with no parameter left are errors at the argument.
- **The marker stays at the value:** `f(dst = &v)`, `f(buf = move b)` (section 26).
- **Generic binders** are parameters like any other (`Simd(f32, Scalable = true)`, section 19).
- **Variadics.** A variadic parameter (`...args`, section 34) takes the positional arguments left after the others are filled. It can't be
  named, and a parameter after it can only be given by name.
- **A trailing closure** (section 41) is the last positional argument.
- **Overloads.** The names take part in resolution: a candidate without a parameter of that name is not viable, so `f(n = 1)` and `f(s = "a")`
  can pick different overloads.
- **Names are part of the contract.** Renaming a parameter breaks the callers that name it, so a rename is an API change (`@deprecated` can
  keep an old name as an alias for a release). Closures do **not** inherit expected parameter names implicitly; they use explicit `|...|`
  names, inline `fn(...)`, or positional `$0`, `$1`, ... (section 41).
- **Function types carry names** (`fn(size: usize, align: Align)`). They are part of how a call through the pointer is written, not of the
  type's identity: `fn(n: usize)` and `fn(size: usize)` are the same type, and a call uses the names of the type it is made through.

### Partial application

A call whose arguments leave parameters open is not made: it is a function of the open parameters.

```text
add   :: fn(a: i32, b: i32) -> i32 { a + b }
clamp :: fn(x: i32, lo: i32, hi: i32) -> i32 { ... }
draw  :: fn(shape: Shape, color: Color = .black, width: f32 = 1.0, dashed: bool = false) { ... }

inc   := add(_, 1)                   // fn(a: i32) -> i32
inc2  := add(b = _, a = 1)           // fn(b: i32) -> i32: a hole by name
c     := clamp(lo = 0, ..)           // fn(x: i32, hi: i32) -> i32: the rest stay open
edge  := clamp(_, .., 255)           // fn(x: i32, lo: i32) -> i32: after `..`, positions count from the end
red   := draw(color = .red, ..)      // fn(shape: Shape, width: f32 = 1.0, dashed: bool = false)
push  := xs.push(..)                 // a bound method: fn(x: T)
ys    := xs.map(clamp(_, 0, 255))    // the hole is clamp's: map gets a fn(x: i32) -> i32
zs    := xs.map(_ * 2 + 1)           // curried placeholder expression: { $0 * 2 + 1 }
comp  := f(g(_))                     // nested placeholder composition: { |x| f(g(x)) }
multi := add(dbl(_), inc(_))         // multi-hole composition: { |x, y| add(dbl(x), inc(y)) }
ms    := xs.map(f(g(_)))             // `f(g(_))` composes; `map` accepts the resulting closure
r     := f(t.view((..)))             // a full range as an argument is parenthesized
```

- **Holes.** `_` as a whole argument, or as a named one's value (`b = _`), leaves that parameter open. `..` as a whole argument leaves open
  every parameter not given; positional arguments after it bind from the last parameter backwards (`clamp(_, .., 255)` binds `hi`). One `..`
  per call. A call with no hole and no `..` is an ordinary call, so a missing argument is still an error, never a partial.
- **The result** takes the open parameters in their declaration order, with their names, types and modes, so it is called like the
  original: `c(5, hi = 9)`. A parameter left open by `..` keeps its default (`red(circle)` is a call); one left out without `..` takes its
  default and is gone. A variadic parameter left open stays variadic; it can't be a `_` (it is many arguments).
- **Evaluated once.** The given arguments are evaluated where the partial is written, left to right, and kept: `scale(_, k())` calls `k`
  once, where `{ scale($0, k()) }` calls it each time. Each is kept as its parameter's mode passes it, by closure rules (section 41): a `move`
  parameter moves the value in, an `in` one borrows it for as long as the partial lives. The result is a closure, or a plain function
  pointer when nothing is kept (`add(_, _)` is `add`). Compile-time known values are not baked: `bake` does that (section 19).
- **Whose hole (placeholder expressions & function composition).** A hole `_` belongs to the enclosing contiguous expression (`_ * 2 + 1`, `_.len()`, `clamp(_, 0, 255)`) up to a call-argument boundary, so higher-order calls like `xs.map(clamp(_, 0, 255))` or `xs.map(g(_))` receive the closure directly. When an outer call receives a curried placeholder argument (`f(g(_))`, `a(b(c(_)))`, `add(dbl(_), inc(_))`, `f(add(10, _))`, `xs.map(f(_ * 3))`) and no overload accepts a closure at that parameter, the hole(s) **lift** to the outer call to form the composed closure `{ |x, ...| f(g(x), ...) }`. This works for top-level functions, methods, closure values, and `some fn(...)` parameters alike.
- **The receiver** of `x.f(...)` is the first positional argument (above), so it is given: `xs.push(..)` binds `xs`. A hole for it is
  written as a plain call: `push(_, 1)`.
- **Resolution.** Overloads are chosen by the given arguments and the expected function type together; a `$T` parameter left open needs the
  expected type to fix `T` (a run-time function is not generic, section 19). An ambiguous partial is an error naming the candidates.
- **`..` and ranges.** A lone `..` as a whole argument is the rest marker; the full range as an argument is written `(..)`. `..` keeps its
  range meaning everywhere else (`t[.., 0..4]`, `f(0..n)`, `f(..n)`).
- **No currying.** `f(a)` with arguments missing is an error, never a function: named arguments, defaults, overloads and variadics all
  assume one call takes its whole list. Write `f(a, ..)`. A curried form is a library function at compile time (`curry(f)`, section 19's
  type functions), not syntax.
- **Omitted return-inferred `$T: type` parameters.** A compile-time type parameter `$T: type` whose binder appears in the function's return type may be omitted at the call site whenever the expected return type determines `T`:
  ```text
  x: i32 = unsafe { zeroed() }              // `zeroed($T: type) -> T` infers `T = i32`
  v: Vec(i32) = xs.map(_ * 2).collect()     // `collect(in self, $C: type) -> C` infers `C = Vec(i32)`
  y := unsafe { zeroed(i32) }               // explicit type argument always works too
  ```
  Without an expected return type, omitting `$T` reports `E278` asking for a type annotation or explicit type argument.
  A parameter written `@written $T: type` is never inferred: the call must name it. The conversions that can lose a value
  are written so (`to :: fn(self, @written $U: type) -> U`), which leaves `x.to()` lossless: `i64` to `i32` is `x.to(i32)`.
- **Overloading on the result (Swift's rule, built).** Overloads that take the same parameters and differ only in what they
  give (`zero :: fn() -> i32`, `zero :: fn() -> i64`) are told apart by the type expected where the call is read: a typed
  local, a parameter, a return. With nothing expected it is E313, listing them. Overloads that differ in their parameters
  are told apart by the arguments, never by the result (E277 when the arguments fit both). Use it for conversions a type
  asks for (`n: i32 = parse(s)`) and constructors with no arguments (`zero()`, `empty()`).
- **`e.(T)` says the type of `e` inline**, so a call chains without a declaration: `zero().(i64).abs()`, `parse(s).(f64) * 2.0`.
  It is `e` fitted to `T` as a typed local's value is: an overload on the result picks by it, a literal takes it
  (`300.(i64)`), and a value of another type is a mismatch. It converts nothing (that is `.to(T)`, `.cast(T)`); it is not an
  `as` (section 29).

*Not built yet:* a tuple cannot be taken apart in a declaration (`(a, b) := pair()`): use `match`, `is` or `for (a, b) in`.

## 22. Operators

### Lexing and fixity

- An operator token is a maximal run of operator characters (the set in `char_utils.rs`: ASCII `/ = - + * % < > ! & | ^ ~ . ?`
  plus the Swift-style Unicode ranges). A `.` is part of the run only if the run starts with one (`..`, `...`, `..<`,
  `.+`); `+.+` lexes as `+` then `.+`, and a lone `.` is member access. `.*` (the dereference, section 27) is a token of its own
  and never starts a longer run, so `p.*.x` is `p`, `.*`, `.x`. The lexer never consults the grammar.
- Fixity is chosen from whitespace (Swift's rule): a token's left side is *bound* if it has no leading space, its right
  side is bound if the next token has none. Unbound left and bound right is prefix, bound left and unbound right is
  postfix, otherwise infix. Delimiters count as whitespace: the left side is unbound if the
  previous token is an opening delimiter, a comma, a semicolon, a colon, or there is none; the right side is unbound
  if the next token is a closing delimiter, a comma, a semicolon, a colon, or there is none. Both bits derive from
  `has_leading_space` and the token kinds, so the lexer needs no change.
- The choice is strict, with no fallback: if the chosen fixity is not declared for the token,
  it is an error with a help ("`<+>` has no prefix form; write `a <+> b`"). Adding a fixity then only turns former
  errors into parses and never changes the meaning of valid code.
- A line end is whitespace for this rule, so an operator at the start of a line is infix when a space follows it (`+ b`) and prefix when
  none does (`-b`); section 44 uses that to decide whether the line continues.
- There is no unary `+` and no `++` or `--` (section 44): `+` is infix only, and `x += 1` increments.
- `<` and `>` are plain operators (generics use `$T`), so there is no `>>` splitting. There are no word operators (`and`,
  `or`, `not`): only symbol runs are operators.
- *(Proposed.)* Two rules for operators next to pointers and `.`: an operator run that is not declared in a prefix position
  is split into the longest declared prefix operators from the left (`**p`, `&&x`; a declared `**` still wins), and an
  operator with no space on its left and an immediately following lone `.` is postfix (Swift's rule), so `x?.y` parses as
  postfix `?` then `.y`. Without the second rule `x?.y` would be infix, which corrects an earlier claim.

### Declaring an operator

```text
+   :: @operator(.infix, group = .addition)
-   :: @operator(.infix, group = .addition)
-   :: @operator(.prefix)                                   // same token, another fixity
&&  :: @operator(.infix, group = .logicalAnd, lazy = .rhs)
<+> :: @operator(.infix, group = .addition)                  // a user token
```

- `@operator(...)` is a value directive that builds an `Operator` value and registers it into the grammar when its node
  finishes, by the same path and with the same rules as `fn.syntax`: visible below the declaration, scoped to the
  block, and from another package only through a syntax import or the trusted list (section 23).
- There is one declaration per (token, fixity) in the grammar visible at a point. A second one is an error (no
  `@shadow`). A package may add a fixity that doesn't exist yet for a token. The stdlib's operators are in the base
  layer, so nobody can redeclare `+`. Compiler-owned tokens (`=`, `:=`, `::`, `:`, `.`, `->`, the delimiters) can't be
  declared. Two user packages that declare the same token clash only in a file that imports both.
- The data model is in the language, with `@compiler` bindings as in section 10:
  ```text
  Fixity   :: enum { infix, prefix, postfix }
  Group    :: enum { shift, multiplication, addition, range, comparison, logicalAnd, logicalOr, assignment }
  Laziness :: enum { none, rhs }
  Operator :: struct { token: Token, fixity: Fixity, group: Option(Group), lazy: Laziness = .none, name: str = "", base: Option(Token) = none }
  ```
- Groups are a fixed stdlib enum in v1, tightest to loosest after postfix and prefix: `shift`, `multiplication`,
  `addition`, `range`, `comparison` (non-associative: `a < b < c` is an error), `logicalAnd`, `logicalOr`,
  `assignment` (right-associative). Bitwise operators follow Swift, not C (`&` with multiplication, `|` and `^` with
  addition), so `a & b == c` means `(a & b) == c`. Prefix and postfix bind tighter than every infix group and need no
  group. User-defined groups are later (they need partial-order merging across imports). The parser's binding powers
  are dense integers derived from the group order, in the same layered tables as forms.
- **The subscript** `[]` is declared the same way with its own fixity, `[] :: @operator(.subscript, name = "index")`, and overloaded
  with `fn.op.subscript`: the receiver first, then one parameter per index (`a[i, j]`). `[]` directly before `::` is one token; anywhere
  else the brackets are a group (`[]` is an empty array).
- `name:` is the word error messages use ("no addition (`+`) for (Vec2, i32)"), and `base:` names the operator a compound
  assignment derives from (`+= :: @operator(.infix, group = .assignment, base = +)`: `a += b` is `a = a + b` unless
  overloaded). There is no `trait:` field: operators are not linked to traits (section 20).
- `lazy = .rhs` is a property of the operator, so every overload agrees. The overload's parameter is an ordinary
  `bool`; the right side is evaluated on first use inside the body (call-by-need), which is a branch once inlined.

### Overloads

```text
+ :: fn.op(a: Vec2, b: Vec2) -> Vec2 { ... }          // binary (infix)
- :: fn.op.prefix(a: Vec2) -> Vec2 { ... }
! :: fn.op.postfix(a: Vec2) -> Vec2 { ... }
```

- An overload is an ordinary function named by the token. It needs the token declared with the matching fixity in the
  grammar visible at that point, so you can't overload a token you couldn't write. No syntax privilege is needed.
  `fn.op` is a flavour with `.prefix` and `.postfix` sub-flavours: flavours are a path, not a single dotted part.
- Lookup is the lexical scope plus the packages of the operand types, and extensions follow section 20. Resolution is by
  operand types through a cache keyed by (operator, operand type ids), so the common case is one hash lookup. A literal
  operand takes its type from the other operand when it fits, otherwise it defaults late.
- Primitive operators are stdlib `fn.op` definitions over `fn.ir` bodies, always inlined, so the optimizer folds them;
  the compiler builds nothing in beyond the IR.
- Compound assignment (`+=`, ...) is an ordinary operator in `.assignment` taking a mutable place. With no overload,
  `a += b` falls back to `a = a + b`; an explicit overload allows in-place updates. The mutable-parameter mode belongs
  to the ownership design (pending).

### Operators as values

An operator is a function named by its token, so it goes where a function is expected, like any function name (functional languages'
`(+)`, with no parentheses):

```text
total := fold(xs, 0, +)
ys    := zipWith(*, a, b)
xs.sort(>)
op    := +                           // needs a type: one overload, or `op: fn(i32, i32) -> i32 = +`
neg   := xs.map(-_)                  // fixity by a section, when the arity doesn't decide
```

- A lone operator token as a whole argument or a whole value is the operator as a function value; the parser makes it a name.
- **Which overload** comes from the expected function type, as for any overloaded name. Its arity picks the fixity: `-` is negation for
  `fn(A) -> A` and subtraction for `fn(A, B) -> C`. Where the arity doesn't decide (`!` is both prefix and postfix), the bare token is an
  error and a section says it: `!_` or `_!` (section 21).
- **Lazy operators** (`&&`, `||`, `??`, `lazy = .rhs`) as values take both arguments evaluated: a function has no call-by-need parameter. The
  operator form keeps the short circuit.
- **Not values:** `?` (it returns from the enclosing function) and `=` (a statement). A compound assignment (`+=`) is a value taking its
  place as `inout`: `fn(inout a: A, b: B)`.
- When a lone operator would be read as something else, parentheses make it a value: `(..)` is the full range, `(-)` the operator.

### Operators and forms

- **Follow-set stops.** When a form captures `.expr` and a literal token follows it in the pattern, that literal ends the
  expression even if the token is a declared operator. The matcher passes the stop set (the FIRST set of what follows)
  into the Pratt loop, which checks it before treating a token as infix. Without it, declaring `=>` would break every
  `match` arm form.
- Entry forms are tried first at a statement or item start. A statement beginning with an operator token that a form
  also begins with must be parenthesized or reordered; the error says so.
- The expression parser is precedence climbing over `Expr` frames (section 18); operators build `Binary`, `Prefix` and
  `Postfix` nodes in post-order.
- Deferred: passing an operator as a function value (`reduce(xs, +)`).

*Not built yet:* a lone operator passed as a function (`fold(xs, 0, +)`) is refused; pass a closure or a section. Operator functions declared inside a function
body are not found, since local functions are not overloaded. `@operator` with `.subscript` adds nothing: brackets are built in.

## 23. Trust: syntax and permissions

### Trusted syntax list

- The build script holds a list of trusted packages (`w.trustSyntax(pkg)`, `w.untrustSyntax(pkg)`). `core` and `std` are
  on it by default (in that order, section 14) and can be removed, so syntax has no library exception. Only the root script edits it, it is frozen
  before the first file is registered, and it is ordered: a trusted package sees only the trusted packages listed
  before it. A dependency can't promote itself.
- **(Pending confirmation of the meaning of "global")** The forms of trusted packages are layer 0 of every file's
  grammar: active with no `use`, never blocking the parse, with one base table cached by the hash of the list. Names
  are never implicit: a trusted package's functions and types still need a `use`. Trusted packages are parsed first,
  in list order. Any other package's forms need an explicit syntax import (`use.syntax`). A trusted package's own files
  don't see its forms implicitly (it is not listed before itself): they write `use.syntax .syntax`.
- The trust list controls grammar visibility only. The compiler-tree privileges of section 14 (`builtin`, `@compiler`,
  `@intrinsicsApi`) still belong to the stdlib package selected by the driver.

### Permissions for external packages

- Permissions govern code that runs at compile or build time (the build script, comptime functions, `#run`, functions
  producing `@paste` sources) from **external libraries** only. **The stdlib and your own workspace** (the root package,
  and packages the build script marks `own: true`) have every permission, with nothing to declare or grant. The class
  comes from the build script, so a dependency can't mark itself own. A compiled program's runtime is not sandboxed.
  Form bodies stay pure whatever the grants.
- **Trying your library as its users get it.** A library's own repository is a workspace, so it needs no grants; it can
  still run as a dependency would, to check that `package.dk` declares all it uses and that both sides of
  `build.granted` work: `w.emulate(pkg, .declared)` allows what it declares, `w.emulate(pkg, [.net])` just those, and
  `w.emulate(pkg, [])` nothing (`dark test --emulate=none` from the command line). An emulated package gets the errors a
  user would. Names are placeholders.
- **A package declares what it needs**, so it can be audited before any of it runs: `permissions :: [...]` in its
  `package.dk`, a literal list the toolchain reads without evaluating the file. Its setup, `#run`s, comptime functions and
  `@paste` producers may use only what is both declared and granted. A use that is not declared is an error whatever is
  granted; a declared capability that is not granted stops the build before the package's code runs, naming what to add
  to `build.dk`. A new version that declares more needs a new grant.
- **The default build trusts every package.** It calls `w.grantDeclared()`: each package gets everything it declared,
  required and optional, `native` and `rawFlags` included, with no exceptions. A package still cannot use what it did
  not declare, and the lock records each declared list, so auditing is the user's. **A `build.dk` of your own grants
  external libraries nothing until it says so:** call `std.build.default(w)`, or `w.grantDeclared()`, or grant library
  by library.
- **Optional permissions, and asking what was granted.** A library that can do with or without a capability lists it in
  `optionalPermissions :: [...]`, beside `permissions`: the build goes on when it is not granted. `build.granted(cap)`
  (`core.build`, beside `build.define`) is a compile-time `bool` for the **asking package's** own grant, so the library
  can choose with `#if`; `setup` asks the same of its handle, `p.granted(cap)`. It is true only when the grant covers the
  whole of what is asked (a narrower `fs.read` glob is a no). Asking about a capability the package declared in neither
  list is an error, so the two lists stay complete. No package can ask what another was granted. The answers are part of
  the configuration hash, so changing a grant rebuilds what asked. To try a library without an optional capability,
  grant by name instead of with `w.grantDeclared()`.

```text
// package.dk
permissions         :: []
optionalPermissions :: [.net]

// in the library's sources
build :: use core.build

tables :: fn() -> Tables {
    #if build.granted(.net) { return downloaded() } else { return bundled() }
}
```

- Capabilities: `fs.read(globs)`, `fs.write(globs)` (default: the build directory only), `net`, `env`, `process`,
  `clock`, `random`, `rawFlags`, and `native` (= `asm` | `ffi`, which implies all; not the language's `unsafe`, section 27). Granted per package by the root script:
  `w.grant("codegen", .fsRead("src/**"), .fsWrite(buildDir))`, `w.grant("legacy_native", .all)`. For an external library: with the default build,
  every declared capability; in your own `build.dk`, none until granted.
- **`rawFlags`** lets a package pass its own strings to the compiler and linker. A linker or LLVM flag can load a
  plugin, so this is as much trust as `native`, and what it adds reaches the whole program, not only the library. It is
  declared like any other, and the lock records the exact flags each package added, so a change in them shows in review.
- **Static effects.** Each function has an effect set inferred from the ops and builtins it calls (builtins and
  dialect ops declare theirs; `asm` and extern calls are `native`). Effects flow to callers. A comptime run is checked
  once at its start against the grant of the package that defines the running code. A package calling another's
  effectful function needs that effect itself, which closes the confused-deputy case without stack inspection. Own
  code passed to external code as a callback keeps its own power, since external code can't name it.
- **Dynamic backstop.** Every host function that touches the outside world checks the running task's grant, for calls
  the static analysis can't see. The VM refuses to load a function whose effect set exceeds the task's grant: one
  check at load, nothing per instruction.
- **Asm and ffi** run only under the `.all` grant (the VM and the JIT refuse otherwise), because they can issue a
  syscall around the checks. `native` infects callers, except through a contained-boundary attribute (spelling open)
  that states a narrower effect set for callers; only an `.all` package may write it. The build script can also forbid
  language `unsafe` code in a package (`w.forbidUnsafe(pkg)`, section 27).
- Files read by comptime code join the unit's cache key with their content hash. `clock`, `random` and `env` make a
  result uncacheable unless granted explicitly. Effect sets are part of a package's interface hash. Per-package limits
  (`w.limit("pkg", fuel: ..., mem: ...)`) use the VM's fuel and allocation tracking.
- Diagnostics name the chain ("`gen.tables` needs `fs.read` through `std.fs.readAll`; package `gen` has no grant;
  grant it in `build.dk`").

## 24. Numbers (the integer layer)

Status: SInt/UInt/Mask with lanes are decided; the rest of this section is *proposed* until marked otherwise in
section 30. Scalars are the lane count 1, so one set of operators covers every width and lane count (the IR's `arith`
ops accept scalars or vectors of them).

```text
builtin :: use @compiler(builtin)

// the compiler's builders live in one namespace per family: `make` builds the type, `spec` describes it, `is` tests it
SInt :: fn($N: usize, $Lanes: usize = 1) -> type = builtin.integer.make(N, Lanes, .signed)     // an IR `iN`, or `vector<Lanes x iN>`
UInt :: fn($N: usize, $Lanes: usize = 1) -> type = builtin.integer.make(N, Lanes, .unsigned)
Mask :: fn($Lanes: usize = 1) -> type = builtin.mask.make(Lanes)
Float :: fn($F: FloatFormat, $Lanes: usize = 1) -> type = builtin.float.make(F, Lanes)
isize :: builtin.index.make(.signed)          usize :: builtin.index.make(.unsigned)
bool :: Mask()
i32 :: SInt(32)     u8 :: UInt(8)     i32x4 :: SInt(32, 4)     f32 :: Float(.f32)     f32x8 :: Float(.f32, 8)
```

The code is `crates/frontend/src/stdlib/core/base.dk` (`ops.dk` declares the operator tokens; the operators are `fn.op` over inline IR, all `@inline`).

- A comptime value parameter may have a default; an omitted argument takes it, and `SInt(32)` and `SInt(32, 1)` are one
  instantiation. `Float` takes a format and not a bit count (`bf16` and `f16` are both 16 bits); `Mask` has no width.
- Generic code reaches the pieces through `extend` (`SInt($N, $K) { Scalar :: SInt(N); Unsigned :: UInt(N, K); bits :: N;
  lanes :: K; splat; zero; min; max }`), not through a separate `Simd` type. Kinds are traits (`Signed`, `Unsigned`,
  `Integer`) answered from the type info of section 25.
- One body per kind covers every width and lane count; IR appears only at the leaves. Multiplication and conversions are
  written in the language (`a.to(Wide) *% b.to(Wide)`, then check that it fits).
- **Overflow (proposed).** `+ - *` and prefix `-` are checked and trap with a message (`cf.assert`), in every build, and
  the optimizer removes the checks it can prove. `+%` wraps and `+|` saturates (Zig's spelling); `overflowingAdd` and
  friends return `(value, bool)`. Unsigned scalars also provide carrying/widening primitives (`carryingAdd`,
  `borrowingSub`, `wideningMul`, `carryingMul`, `carryingMulAdd`, `wideningDiv`) backed by `arith.addui_extended`,
  `llvm.intr.usub.with.overflow`, and `arith.mului_extended` on CPUs with portable GPU fallbacks; `std.core.bigint`
  builds freestanding, comptime-capable multi-limb kernels (Karatsuba, Toom-3, Schönhage–Strassen FFT/NTT,
  Möller–Granlund & Burnikel–Ziegler division, `divExactBy3Limbs`) on top of them. A vector `+` traps if any lane overflows.
- **Comparisons.** `.==`, `.<` and the rest are lane-wise and return `Mask(lanes)` (a plain `bool` for scalars); `==`
  returns one `bool` (all lanes equal); `<` exists for scalars only. `.&` and `.|` combine masks. `any`, `all` and `select`
  are functions.
- **Division and shifts (proposed).** `/` rounds toward zero and `%` takes the dividend's sign; both trap on zero and on
  `MIN / -1` (any lane). The shift amount is the unsigned counterpart of the same width and lanes and must be below the
  width, else trap; `<<%` masks it. `>>` is arithmetic for `SInt` and logical for `UInt`. Rotates, `popcount`,
  `leadingZeros`, `trailingZeros`, `byteSwap` and `reverseBits` are functions over the IR's intrinsics.
- **Conversions (built).** None implicit, and no mixed-signedness operators. Value conversions are unified under `From` and the
  `.to(...)` method (with value-pattern overloads, section 7):
  - `x.to(T)` — lossless / infallible conversion (delegates to `From(Self)` on `T`).
  - `x.to(T, .try)` — checked conversion returning `Result(T, RangeError)`.
  - `x.to(T, .wrap)` — wrapping / truncating conversion (`(bits - 1).to(T, .wrap)` keeps the low bits).
  - `x.to(T, .clamp)` — saturating conversion clamped to `[T.min, T.max]`.
  - `x.to(T, .bits)` — same-width bitwise reinterpretation (`f32` ↔ `u32`, etc.).
  There is no cast operator. Pointers keep `p.cast(T)` (a `Ptr(U)` as a `Ptr(T)`, the same address; making it is safe, using it is not,
  section 27) and enums keep `e.tag()` (section 39). `p.cast(T).write(x)` reads left to right where an infix `as` needed `(p as *T).write(x)`.
- **Literals (proposed).** An integer literal is an arbitrary-precision comptime value that takes the type its context
  asks for if it fits (an error otherwise); with no context it defaults to `i32`, late. A string's prefix is a name glued to it, the same way: a type makes the string that type through its `fromString` (`Path"/tmp"`), and a function declared `fn.prefix` is given it (`sql :: fn.prefix(text: str) -> Query`, then `sql"select 1"`; an interpolated string `re"a{x}"` becomes the parameter's type as any interpolation does). Any other name is E314. A suffix is a name glued to the literal: a type fixes the literal's type (`5u8`, `2.5f32`), and a function declared `fn.suffix` is given the literal (`ms :: fn.suffix(n: i64) -> Duration`, then `2ms`; its one parameter's type is the literal's). Any other name is E311. An exponent needs a `.` (`1.0e3`): `1e3` reads as the suffix `e3`. A
  prefix `-` on a literal folds into it (`-128i8` is valid). `v + 1` broadcasts through a mixed-operand overload.
- **`usize` and `isize` (proposed)** are their own lane types over the IR `index` (memrefs index with it), with explicit
  conversions to fixed widths.
- **Ranges (proposed).** An integer type may hold fewer values than its width allows: `u32 within 0..=100` is `0 <= N <= 100`
  (`within` is the compiler's construct word, as `is` is: an integer type on its left, a compile-time range on its right, `lo..hi` or `lo..=hi`;
  ranges bind tighter, so no parentheses), and `NonZero(T)` is `T within 1 ..= ~0` (spaced: `..=~` would be one operator run). The range is part of the integer type (`builtin.integer.within(T, lo, hi)`, with
  `lowOf(T)`, `highOf(T)` and `Base(T)` beside it), so it follows a value through variables, parameters, fields and generics,
  and nothing is carried at run time: the IR sees a plain `iN`, and the bounds are a hint to the optimizer (LLVM's `range`).
  - A range with `lo > hi` wraps: `lo` up to the largest value, then the smallest up to `hi`. That is how `NonZero(i32)` says
    "everything but 0" with two numbers (`~0` is `-1`, so `i32 within 1..=-1`), and an unsigned `~0` is its largest.
  - Restricting a restricted type intersects the ranges; if the result is not one run, it is an error.
  - A restricted type converts to its base type for free (same storage). The other way is checked: `NonZero(u32).new(x)` gives
    `Option(NonZero(u32))`, and `unsafe` skips the check (the VM asserts the range in a debug build, as it checks other unsafe code).
    `x.to(T)` into a restricted `T` traps on a value outside the range in every build, `--safety off` included, since the range is
    taken as true from there on; `.to(T, .clamp)` and `.to(T, .try)` do not trap.
  - **Operators give back the base type**: `a + b` of two `NonZero(u32)` can be 0, so the integer operators take the base of
    their operands (`(a: Integer, b: Base(a.Type)) -> Base(a.Type)`) and the range is lost unless a library overload keeps it
    (a checked `*` of non-zero unsigned integers is non-zero).
  - **The free patterns.** The patterns of the width that the range does not hold are one run after `hi`, so `nicheOf(T)` is
    that run's first pattern and its length. `bool` is `u8 within 0..=1`, a pointer is `address within 1 ..= ~0` (`Ptr(T)` is
    non-null), an `iN` that does not fill its storage is `storage within 0..=2^N - 1`, an enum's tags are `u8 within 0..=n - 1`.
    `Option(T)` keeps `T`'s storage and uses the sentinel the free patterns give (see section 5, optional values).
  - **The algorithms** are plain functions in `crates/dil/src/parser/ir/range.rs`, which the compiler's builders call: `IntRange::intersect` is `within`
    (the result must be one run), `IntRange::free` is `nicheOf`, `optional_sentinel` picks where `Option(T)` keeps none (a range: the first free pattern after `hi`; no range
    and a width that does not fill its storage: all ones of the storage; a full-width integer: none), and `packed_field` and `optional_packed_field` give the bits a packed
    field takes and what it stores (`x - lo`). They are tested against brute force for every range of the small widths, and the VM's check against them.
  - **In the IR** a restricted integer is a plain `iN`; where a value is made the front end writes `arith.assume_range %x {lo, hi}`, and on the
    parameters and results of its functions `{lo, hi}` (bit patterns in unsigned order, wrapping when `lo > hi`). They lower to `llvm.intr.assume` for LLVM, which
    folds comparisons against the range, plus LLVM's own `range` attribute on the argument and the result, and to a `cf.assert` in the VM that names the value
    (`attributes.md`, "Ranges"). `Range` has `holds`, `new` (checked), `newUnchecked` (`unsafe`, `builtin.integer.assume`) and `get` in `base.dk`.
- **VM and JIT.** Integers of any width up to the arithmetic limits and vectors of wide integers run in both. Wide
  integers (over 128 bits) are written to and read from memory (size padded to 16, alignment 16), and a fixed vector has
  a layout when its total size is a power of two (LLVM pads any other, so it has none here); a `memref` of either lowers.
  Whether the JIT compiles every wide-integer operation natively or keeps some in the VM is unchecked.

## 25. Type information

A Jai-style record per type, used for introspection at compile time and at run time.

- **Comptime and runtime from one layout.** At compile time `typeInfo(T)` is answered from the type interner (the `type`
  value is the id). At run time it is a pointer to a static record in a blob. One layout function produces both. A type
  that is compile-time-only (section 4) has no runtime record.
- **The record.** A 16-byte header (tag, flags, align, size, name as a self-relative offset) and a payload that depends on
  the tag; strings and pointers are self-relative offsets, so the blob is position-independent. Records are emitted on
  demand, only for types reachable from a `typeInfo(T)` call (the transitive closure over members), deduplicated by the
  interner. For an instance of a type constructor the record also holds the constructor and its arguments (`SInt` with
  `32, 1`), so `info.ctor == SInt` replaces name tests and generic code can read `args`.
- **Where the information comes from.** The IR is signless and structural (`SInt(32)` and `UInt(32)` are both `i32`, and
  a transparent type lowers to the bare field type), so the information comes from the language type: derived from the
  declaration for structs, enums, unions, arrays, pointers and functions, and declared with `@typeInfo(...)` by library
  primitives (`SInt`, `UInt`, `Mask`, `Float`). `Signed(T)` is a test on that record.
- **Declaring a record by hand: `@typeInfo(...)`.** The compiler derives the record of a struct, enum, union, array,
  pointer or function from its declaration. It can't derive the meaning of a library primitive from its shape:
  `SInt(32)` and `UInt(32)` are both `@repr(transparent)` over an IR `i32`, with the signedness and lane count only in
  the library. So such a type states its record, as an attribute on the type-constructor expression:
  `@typeInfo(.integer(signed: false, bits: N, lanes: Lanes)) @repr(transparent) struct { ... }`. The argument is a value of a
  compiler-bound enum of record kinds (`.integer(signed, bits, lanes)`, `.float(format, lanes)`, `.mask(lanes)`,
  `.pointer(to)`, ...), and the compiler copies it into the record (the `Int` tag, the `signed` flag, bits and lanes). It
  checks the spec against the layout: `bits * lanes` must match the size of the representation, so a spec that says 32
  bits for a `raw: i64` is an error. Only library primitives need it; `Signed(T)`, `lanesOf(T)` and `T.Info` reflection
  read what it wrote.
- **IR first.** The language's own struct and enum forms don't exist yet, so the record is defined in IR (a `type.def`
  with a tagged union payload) and `typeInfo` is a compiler-provided function. The language-to-IR mapping is one to one
  (section 4), so when the language can declare `TypeInfo` it must produce the identical IR type; a test compares the two.
  First slice: integers, floats, masks, pointers, arrays, plain structs (members with names, types and offsets), and
  `ctor` and `args`. Enums with value names, functions, attributes and argument names come after.
- **The record in the language.** A 16-byte header written once, member structs that start with it (`using head`), and
  one `@repr(c) enum: u8` over them. The enum adds the tag; the union of the member structs follows it, so a record is 32 bytes
  (checked in the IR: header 16, payload at offset 4, largest variant 28, alignment 4):
  ```text
  @repr(packed) Flags :: struct { isPacked: bool, isTransparent: bool, comptimeOnly: bool, signed: bool, huge: bool, hasOrigin: bool, hasAttrs: bool, copy: bool }   // one byte

  Header :: struct {
      flags:       Flags,
      alignLog2:  u8,
      extra:       Extra,               // 16 bits for a small per-kind value: `IntExtra { restricted }`, `ArrayExtra { form }`, `RecordExtra`, `FunctionExtra`, `VariantsExtra`
      index:       u32,                 // this record's own number in the array
      size:        u32,                 // 0xFFFFFFFF with `huge`: the real size is in the cold table
      name:        RelStr,              // the display name: `i32`, `Vec(i32)`
  }

  IntInfo      :: struct { using head: Header, bits: u32, lanes: u32 }                       // `signed` is in the flags
  FloatInfo    :: struct { using head: Header, format: FloatFormat, lanes: u32 }
  MaskInfo     :: struct { using head: Header, lanes: u32 }
  PointerInfo  :: struct { using head: Header, to: TypeRef }
  ArrayInfo    :: struct { using head: Header, len: u32, elem: TypeRef }                      // `huge`: the real length is cold; `form` is in `extra`
  RecordInfo   :: struct { using head: Header, members: RelSlice(Member) }                    // layout and isUnion are in `extra`
  VariantsInfo :: struct { using head: Header, variants: RelSlice(Variant), tagType: TypeRef }
  FunctionInfo :: struct { using head: Header, params: RelSlice(Param), result: TypeRef }

  @repr(c) TypeInfo :: enum: u8 {
      int(IntInfo),  float(FloatInfo),  mask(MaskInfo),  pointer(PointerInfo),
      array(ArrayInfo),  record(RecordInfo),  variants(VariantsInfo),  function(FunctionInfo),
      opaque(Header),
  }
  ```
  - **Why 32 bytes:** every field has alignment at most 4, so the union is 4-aligned and the tag takes a 4-byte slot,
    not 8. Two records fit a 64-byte cache line without straddling, and `index * 32` is a shift.
  - **Moved out of the hot record** (to the cold region, read by index): the origin of an instance of a type constructor
    (`originOf(info)`, present when `hasOrigin`), sizes of 4 GiB or more, and array lengths of 2^32 or more (`huge`).
    The accessors `sizeOf` and `lenOf` hide the escape.
  - References to other records are `TypeRef`, a dense `u32` index into the record array (members, variants, params and
    strings stay self-relative slices). The blob has a header and three regions: the hot records array, the string pool
    and the cold data (members, origins, huge sizes); it records the info level and a hash of the target.
  - With a nested `@repr(c)` enum layout the member structs are real types: a `Ptr(IntInfo)` is the record address plus 4, and
    `match` binds it. A first-field `using` makes it convert to a `Ptr(Header)`.
  - The earlier checked layout (a union of tag-first variants, 40 bytes) is the compact form; the nested form is smaller
    here because the header was shrunk to 16 bytes and every field to alignment 4.
  Self-relative pointers (`RelPtr`, `RelSlice`, `RelStr`) are offsets from the address of the field that holds them, so
  they are read through the original record, never a copy. The Rust writer derives every offset from this declaration
  (bound with `@compiler`) and stores through the VM's aggregate store. The vtable header (`VTableHeader`) follows the same
  style; there are no trait records.
- **The rest of the layer** (accepted: the 16-bit `extra` slot for small per-variant values, and the `huge` escape for sizes
  and lengths of 4 GiB or 2^32 elements and more, which keep records at 32 bytes):
  ```text
  @repr(packed) TypeRef :: struct { index: u31 }                       // resolves to base + index * 32; a reference that may be empty is `Option(TypeRef)`: packed, so its tag is the spare bit, still 4 bytes

  Member  :: struct { name: RelStr, type: TypeRef, offset: u32, flags: u32 }
  Variant :: struct { name: RelStr, value: i64, payload: TypeRef }           // payload is null for a plain variant
  Param   :: struct { name: RelStr, type: TypeRef, mode: Mode }

  // the cold region, read by index and only when the flags say there is something
  Origin    :: struct { index: u32, ctor: RelPtr(Ctor), args: RelSlice(Arg) }    // sorted by `index`; `hasOrigin`
  Ctor      :: struct { name: RelStr, path: RelStr }                              // `std.number.SInt`
  Arg       :: struct { isType: bool, type: TypeRef, value: i64 }
  HugeEntry :: struct { index: u32, size: u64, len: u64 }                         // sorted by `index`; `huge`
  RangeEntry :: struct { lo: u128, hi: u128, index: u32 }                         // sorted by `index`; `restricted` in an integer's `extra`: the bit patterns of its range

  BlobHeader :: struct {
      magic: u32, version: u32,
      target:  u64,                       // a hash of the target triple: the layout is baked for it
      level:   InfoLevel,                 // none, minimal, full (a build setting, `build.dk`)
      records: RelSlice(TypeInfo),        // hot, 32-byte stride, indexed by TypeRef
      names:   RelPtr(StrData),           // cold: the string pool
      members: RelPtr(u8),                // cold: member, variant and param arrays
      typeAttrs: RelSlice(TypeAttr), memberAttrs: RelSlice(MemberAttr),   // cold, sorted by record
      origins: RelSlice(Origin),          // cold
      ranges:  RelSlice(RangeEntry),      // cold: the range of each restricted integer
      huge:    RelSlice(HugeEntry),       // cold
  }

  Any :: struct { type: Ptr(TypeInfo), data: Ptr(u8) }                  // `in Any` is a view, `Any` an owner (section 26); stdlib any.dk
  extend Any {
      view :: fn(x: in $T) -> in Any { ... }                     // a view of x, no allocation
      box  :: fn(x: move $T) -> Any { ... }                    // an owner, allocated through `context.allocator`
      is   :: fn(self, $T: type) -> bool = self.type == Ptr.of(T.Info)
      get  :: fn(self, $T: type) -> Option(in T) { ... }
  }

  // readers: comptime functions, folded when T is concrete
  sizeOf   :: fn(T: type) -> usize { h := T.Info.head; return if h.flags.huge { hugeOf(h.index).size.to(usize) } else { h.size.to(usize) } }
  alignOf  :: fn(T: type) -> usize = Align.of(T).bytes()
  Signed    :: fn(T: type) -> bool { return match T.Info { .int(i) => i.head.flags.signed, _ => false } }
  // a record's members are behind `T.Info.detail`, an `Option` of a pointer to the variant that describes the type:
  //   #match T.Info.detail { .some(d) => { #match d.* { .record(r) => { ... }, _ => {} } }, .none => {} }
  originOf :: fn(T: type) -> Option(Ptr(Origin)) { ... }               // a lookup in the cold table
  ```
  Open: the exact encoding of `extra` (array form; record layout and isUnion), the `match` pattern syntax that binds a
  variant's struct as a reference (`.int(i)`), and the `if` expression used in `sizeOf`.
- **The IR's `gen` dialect** (`gen.add`, `gen.lt`, ..., `gen.trait`; see `generics.md`) is the mechanism for kind dispatch
  *inside* IR bodies: each `gen` op has a meaning per kind (integer against float), chosen at specialization. `type.if` is
  gone; a choice by type beyond that waits for trait functions (`gen.call`) or `gen.select_kind`. It can't see signedness or
  constructor identity. The split: language-level questions (overload selection) from type info at comptime; kind
  dispatch inside a body from `gen` ops. A small extension is proposed: shape queries (`"vector"`, `"scalar"`) so `any`,
  `all` and `select` can be one generic IR body.
- **Traits at run time: only vtables, and nothing for `Any`.** A trait is a comptime function; its requirement list, `complete`
  flag and satisfaction answers live in the compiler's cache, and its types are compile-time only (section 4), so a trait has no
  runtime record. Static dispatch is resolved by monomorphization. A `dyn` value (section 20) needs the vtable only: a
  constant global with a small header (size, align, drop, a pointer to the type's record) and the slots in the trait's
  registration order, built where the coercion happens for that concrete type, on demand and deduplicated by
  (type, trait). Comptime code can still read a trait's requirements through the comptime `Requires` value.
  **Skipped for now:** any trait question on an `Any` at run time (`satisfies`, `asDyn`). An `Any` is a payload plus a
  pointer to its type record, and `any.downcast(T)` is an identity comparison (`info == typeInfo(T)`, a key hash across
  blobs) that returns a typed pointer, after which dispatch is static. Later options, recorded: run-time checking would need
  method entries (name, signature, address as a relocation) in the records of types that reach `Any`, a trait function
  that is run-time checkable (it reads type info and calls registration methods only), and a cache per (trait, type); or a
  table keyed by trait identity with sorted (type index, vtable) pairs. An attribute (spelling open) leaves a type out of
  run-time info.
- **Surface syntax.** `T.Info` is the record of `T` and `a.Info` is the record of the type of `a` (`a.Type.Info`); on an expression that
  is a type the member gives the record of the type it denotes, on any other expression the record of its static type.
  A record is a safe read-only view of immortal data (a projection from a static region, no `unsafe`), so a run-time variable of kind
  `type` holds a pointer to its record, and `a.Info == T.Info` is the identity test a downcast uses (one pointer comparison, records being
  unique). `typeInfo(T)` stays as the one `@compiler` built-in underneath: `T.Info` desugars to it. A compile-time-only (section 4) type has no
  run-time record, so `.Info` on it is usable at compile time only. `.Type` is the type itself and never the record.
- **Storage (decided).**
  1. One whole-program blob, built at program assembly: units contribute facts (names, member names and types,
     constructor and arguments, `@typeInfo` payloads, in their cached `.dilm`) and requests (the types whose record
     something asks for); the builder merges them, so what is emitted depends on what the whole program reaches.
  2. Identity across units is a canonical description hashed to 128 bits with a structural check on a match: nominal types
     by declaration path plus the owning unit's hash, instances by constructor key plus argument keys, tuples, arrays,
     pointers and function types by their parts.
  3. Comptime reads the same bytes: the evaluator builds records into an arena in VM memory and returns the address, so
     one reader serves comptime and run time (self-relative offsets make the bytes position-independent).
  4. The header keeps `index` (a dense record number); there are no trait tables.
  5. Info levels as a build-script setting: `none`, `minimal` (tag, size, align), `full` (names and members), plus the
     per-type opt-out attribute.
  6. Layout is baked for the compilation target, also at comptime (cross-compiling reports the target's layout).
  7. One string pool with deduplication, referenced by self-relative offsets.
  8. The blob is one constant global to start with (readable by the VM and the JIT).
- **Keeping the cost of use low (proposed).** (1) Fold `T.Info.field` for a concrete `T` in the front end, so most uses read
  no memory. (2) Emit the blob as per-record or chunked constant globals under 1 MiB, because only constants of that size
  are told to LLVM with their bytes (a load at a known index then folds). (3) Generate per-type code from type info at
  comptime (printing, serialization, comparison) so the run-time walker is only the fallback for an `Any`. (4) Split a hot
  header region (tag, flags, align, index, size) from a cold one (names, members, strings). (5) Order records by the
  function and module that request them, with one canonical record per type: placement near use, never duplication,
  because identity is the record's address. (6) Use the free low bits of an `Any`'s type pointer for a size class or kind.
  (7) References to records by dense index rather than self-relative offset (members and strings stay self-relative).
  (8) A 32-byte hot record (two per cache line) if measurements justify tighter header fields. (9) Interned names compare
  by pointer. (10) Strip by level.

## 26. Values, modes and projections

Status: the model is adopted for design; items marked *proposed* are not final. The aim is a much simpler system than Rust's
references and lifetimes that is still safe: **values, not references**. The IR's ownership verifier (section 4's
attributes, `ownership-design.md`) does the checking, so nothing here adds a type or an inference to the IR.

### Modes

Every type is a value. A parameter is passed by a *convention*, written **in front of its type** (the way results already
are, `-> in T`, and the way function types must, `(inout T) -> ()`, which have no parameter names). The call marks the
argument where it changes meaning, in Hylo's spelling with interchangeable keyword forms and Rust-like relaxed forwarding:

| word | in the signature | at the call | IR | facts for the optimizer |
|---|---|---|---|---|
| `in` (default) | read-only for the call | `f(x)` or `f(in x)` | `{borrow}` | `readonly` |
| `inout` | exclusive, may change | `f(&x)` or `f(inout x)` (or bare `x` when forwarding an `inout` place) | `{mut}` | `noalias` |
| `out` | uninitialized on entry, the callee writes it | `f(&x)` or `f(out x)` (or bare `x` when forwarding an `out` param) | `{out}` | write-only |
| `move` | the callee takes ownership | `f(move x)` | `{own}` | |

**A global and an exclusive parameter.** While a call runs, what an `inout` or `out` parameter points at is reached through it alone. So a
global (or a part of one) is not passed to a function that also uses that global by name, directly or through what it calls (`E378`); one
passed by the default (read-only) mode is not passed to a function that writes it by name. A call of a function value counts as
reaching every function of its signature whose address is taken, a call through `Dyn` every implementation of the method, and a foreign
function every function but those that take an environment (C is only handed C callbacks).

The call is accepted where the bytes reached by name are provably not the ones passed: fields and elements at indices known while
compiling, followed through the calls (`take(&limits[1])` where `take` reads `limits[0]`). Such a parameter is then not marked `noalias`.
Anything not followed, an index only known at run time included, is refused; pass a local copy and store it back instead.

```text
push    :: fn(self: inout Vec($T), x: move T)
consume :: fn(a: move Vec($T)) { ... }
swap    :: fn(a: inout $T, b: inout T) { ... }
make    :: fn(dst: out Vec($T), cap: usize) { ... }         // `dst` is uninitialized on entry
a.push(1)                              // the receiver is implicit: `a` is borrowed `inout` for the call
swap(&x, &y)                           // `&` or `inout` marks local arguments the callee may change
swap(inout x, inout y)                 // equivalent keyword form
make(&buf, 16)                         // `&` or `out` marks `out` arguments (`make(out buf, 16)`)
consume(move a)                        // `a` is dead from here
```
- **Call-site mode markers (`&x`, `inout x`, `out x`, `in x`, `move x`) are markers, never values (`E324`).** They are valid only on call arguments (never `y := &x`), so `&x` can never produce a reference to store, keeping "no reference types"; the parser reads `&` by position and fixity, so it doesn't clash with bitwise `&`. A raw pointer is made with `Ptr.of(x)`, which is safe (section 27: creating a pointer is; reading through it is not).
- **Mode-specific & interchangeable:** `&x` and `inout x` are interchangeable for `inout` parameters; `&x` and `out x` are interchangeable for `out` parameters; `in` / default parameters accept bare `x` or explicit `in x` and reject `&x` / `inout x` / `out x` (so `&` always signals mutation, as in Hylo).
- **Relaxed forwarding (Rust-like):** Passing a local variable (`x := 1`, `p.x`) to an `inout` or `out` parameter always requires `&` or `inout`/`out`. Forwarding an expression that is *already* an `inout` place — an `inout` parameter (`w: inout Dyn(Writer)`, `inout self`), an `inout` loop binder (`for inout x in xs`), an `-> inout T` projection (`s.writer()`), a dereference (`p.*`), or a field/index projection of one — may omit the marker (`debugFields(self, w, f)`, `self.show(w, f)`), though `&w` / `inout w` remains accepted. Method receivers (`a.push(1)`) are always implicit.
- A borrow lasts for the call or the block that made it; **nothing safe can hold one longer**. There are no reference
  types (`&T`) in safe code, no lifetimes in types, no region names in signatures.
- Results are `move` by default (the caller owns what is returned). `self` is `in` by default.
- **`self` takes its mode before its name**, since its type is always `Self`: `fn(self)` is `in`, `fn(inout self)`, `fn(move self)`, `fn(out self)`,
  and `@borrows(...)` goes before it (`fn(@borrows(src) inout self)`). It is the way a pattern carries a mode (`for inout x in xs`). Only `self` has it:
  another parameter writes the mode in its type (`x: inout T`), the same `inout T` that results and function types use. The long form
  `self: inout T` stays for a receiver whose type is not `Self` (a function type such as `fn(self: in Allocator, ...)`, a trait default written
  for `T`).
- **`move x`** ends `x`: the value goes to its destination and `x` is uninitialized until reassigned (proposed: explicit
  for named non-copy values, implicit for temporaries). On a copy type it copies and still ends the variable's use.
- **Use after move** (`E324`) is any read that some path reaches after the value was moved, in a branch, a loop turn or a
  macro's expansion alike. A value handed on through `if`, `match` or `??` moves only where that arm runs, and only when
  what takes the result takes ownership: `borrow(if c { make() } else { s })` leaves `s`, `take(if c { make() } else { s })`
  ends it. It is checked on every body, generic and unused ones too, on the body's lowered form, where each transfer of
  ownership is written.
  `move x.field` is a partial move (the IR tracks fields). You can't move out of an `in` or `inout` parameter's contents or
  out of a slice element; `swap`, `take` and `replace` are functions over `inout`. A type containing `Pinned` can't be moved.
- **Marker traits (`core.marker`, exported in the prelude)**:
  - **`Sized`** (`T.Info.flags.sized`): statically known byte size (false for scalable SIMD vectors and `struct.opaque`).
  - **`Copy`** (`T.Info.flags.copy`) & **`Clone`**: structs and enums are **structurally `Copy` by default** when they do not opt out via
    `: ~Copy` or `: ~Move`, do not declare `@drop` / `@drop(.explicit)`, have no `inout` field, and all owned
    fields/payloads are `Copy`. Use `: Copy` to assert copyability at compile time, `: ~Copy` to opt out, `where Copy(T)`
    to bound generics, and `Clone` (`clone :: fn(self) -> Self`) for explicit duplication on move-only types.
  - **`Move`** (`!T.Info.flags.pinned`) & **`~Move`**: structs and enums are movable by default. Opt out with
    `Node :: struct: ~Move { ... }` or `State :: enum: ~Move { ... }` for address-pinned types defined by their own memory
    address (self-relative pointers `RelPtr`/`RelSlice`, intrusive linked nodes, intrusive vtables). Non-movability
    propagates transitively through owned fields, variants, arrays, and tuples; `~Move` types can never be moved, copied,
    or marked `: Copy`, can be queried in generics via `where Move(T)` / `where !Move(T)`, and `in`/`inout` parameters of
    a `~Move` type are always passed by pointer regardless of size. Dynamic interfaces such as `Writer` and `Allocator` are
    `trait`s dispatched via `Dyn(Writer)` / `Dyn(Allocator)` rather than intrusive non-movable structs.
  - **`Pod`** (`Sized && Copy && ZeroValid && NoPadding && AllBitPatternsValid`), **`Zst`** (`Sized && size == 0`), and
    **`NeedsDrop`** (`T.Info.flags.needsDrop`) — usable both in generic `where` bounds (`where Pod(T)`) and as declarative
    compile-time assertions on `struct`/`enum` headers (`Header :: struct: Pod { ... }`, `Tag :: struct: Zst {}`, alongside
    `ZeroValid`, `NoPadding`, and `AllBitPatternsValid`, checked with `E341` at `Sized`).
- `match` on a place binds each part with the scrutinee's mode (a read reference for `in`, a mutable one for `inout`).

### Projections and view types

- A **projection** is a function whose result mode is `in` or `inout`: `first :: fn(xs: Slice($T)) -> in T`. The caller gets a
  place that is valid while the source is not changed. The checker needs no annotation because of one rule: the result
  borrows from `self`, else from every borrowed parameter. `@borrows(a, b)` on the function names them instead
  (`@borrows(.static)` for immortal data). It lowers to a result whose `holds` names those parameters ([loans.md](loans.md)).
  A view that can't point into such a parameter is a view of what the parameter views, and leaves it free to change: a
  `str` handed back by a parser that stores no bytes of its own (it holds `str`s, `Vec(str)`) points into its input.
- **Nothing moves out of a place something else owns (built).** For a value that has a destructor, what a projection, a `.*` that
  borrows, or a field or element gives is used where it is (read, passed to a borrowing parameter, matched) and is not bound,
  stored, returned or passed to `move`; `b := first(w)` is an error as `b := w.b` is. What a pattern binds out of such a place is
  a view of it too. A `move self` method takes `self` apart, and an `@unsafe` projection or raw pointer answers for itself.
  *(Not yet: such a projection as a function value, since `fn` types have no result mode.)*
- **Mode polymorphism (`$m` / `_`) and safe projection soundness (built).** Functions and trait methods may bind a compile-time
  `Access` mode in their signature (`index :: fn($m self, i: usize) -> m T where m != .move`, `deref :: fn(_ self) -> _ T`),
  avoiding separate `get`/`getMut` or `index`/`indexMut` duplicates. At each call site, `$m` is inferred from call-site markers
  (`&x`, `inout x`, `move x`), return context, lvalue place context (`xs.index(0) = v`), or forwarded from an enclosing `$m`
  function (e.g. `Vec.index` calling `self.buf.getUnchecked(i)`), and monomorphized per concrete mode. Safe functions cannot
  escalate a read-only `in` or `move` parameter into an `-> inout T` or `-> $m T` direct projection (`E324`); only `@unsafe`
  methods (such as `Ptr.deref :: @unsafe fn(in self) -> _ T`, where a raw pointer value can project mutably) may opt in.
- A **view type** (`Slice(T)`, an iterator over one) is an ordinary struct that holds a view, and is *contagiously borrowed*
  (the same propagation as the comptime-only marker): it can live in locals and be passed down but not stored in owned data
  and not returned except as a projection. `Option(in T)` is an optional view.
- Long-lived links are handles or owned boxes, not references (below).
- Immortal data (type records, constants, string literals) is a projection from a static region: a function with no
  borrowed parameter may return `-> in T` only when the compiler knows the data is static. `T.Info` is such a view, so
  reading type info needs no `unsafe`.
- Closures (section 41): captures are inferred by use as in Rust; a borrowed capture can't escape its scope; `move { }` captures by move.
- Costs, stated: no struct holds a long-lived reference field; the data-oriented answer (indices, handles) is also the usual fast layout.

### Arrays and slices

| you write | what it is |
|---|---|
| `FixedArray(T, N)` | a fixed array, `N` a comptime value (`fn(xs: FixedArray(T, $N))`): an owned value stored inline; copies if `T` is copy |
| `Slice(T)` | a slice, a pointer and a length: a view, contagiously borrowed |
| `Vec(T)` | a growable array: owns heap memory, moves, `clone()` is explicit |

- Element access comes from the mode of the place holding the view: `xs: Slice(T)` (in) reads, `xs: inout Slice(T)` writes. There is no
  separate mutable slice type. `xs[i]` is bounds-checked and returns a place (a projection); `getUnchecked` is `@unsafe`.
- An array or growable array converts to a slice at a call argument (a borrow for the call; `a[..]` is the explicit form).
  `a[1..3]`, `a[2..]` and `a[..]` are sub-slices, projections of `a`. The range forms are in section 32.
- A live slice keeps its owner borrowed, so `a.push(x)` while a slice of `a` is used later is an error, which gives what a
  lifetime checker gives from one rule. `splitAt(xs: inout Slice(T), i: usize) -> (inout Slice(T), inout Slice(T))` returns two disjoint views and
  is a safe stdlib function with a small `unsafe` block inside.
- IR: `FixedArray(T, N)` is the `array` type, `Slice(T)` is the library struct `{ptr, len}` with a `{borrow}` or `{mut}` view, and `Vec(T)`
  an owning struct whose buffer is `{own}`.
- **The compiler knows only the storage.** `builtin.array.make(T, N)` is the IR's `array` and `builtin.ptr.make(T)` its `!llvm.ptr`; the
  library wraps each in a `transparent` struct and gives it its methods with `extend` (`#ir` where it must):
  ```text
  @compiler(FixedArray)
  @repr(transparent)
  FixedArray :: struct($T: type, $N: usize) { raw: builtin.array.make(T, N) }
  extend FixedArray($T, $N): Index {
      index :: fn($m self, i: usize) -> m T where m != .move = self.raw[i]       // powers `a[i]` (read & write)
  }

  @compiler(Ptr)
  @repr(transparent)
  Ptr :: struct($T: type) { raw: builtin.ptr.make(T) }
  extend Ptr($T): Deref {
      @unsafe deref :: fn(in self) -> _ T = ...                                  // powers `p.*` and auto-deref inside `unsafe`
  }
  ```
  An array literal is a `FixedArray` (through its binding); indexing the storage itself (`self.raw[i]`) is the compiler's.
- **Slice literals.** Where a `Slice(T)` is expected, an array literal is a `FixedArray(T, N)` and converts as any array does; no trait is involved. Where the
  array lives decides what the slice may do:

  | written | the array lives in | so the slice is |
  |---|---|---|
  | every element constant (`labels = [.{ at = p, text = "a" }]`, `= []`) | immortal read-only data | `@borrows(.static)`: it may go anywhere, a global too |
  | an element computed (`f([a, b + 1])`) | a temporary in the caller's frame, for the call | a borrow for the call, as for any array argument |
  | bound to a name (`xs: Slice(i32) = [a, b]`) | a hidden local of the enclosing block | a view of that local: it can't outlive the block |

  `= []` as a default is the empty slice (a dangling pointer, length 0). A slice literal never allocates: only `Vec(T)` has the allocating
  `FromArrayLiteral` conformance (section 5), so writing `Vec(T)` is what asks for the heap. Returning `[a, b]` as a `Slice(T)` is the ordinary error
  for a view of a temporary, and it suggests `Vec(T)` or `FixedArray(T, N)`. (These are C++'s `initializer_list` and Rust's temporary rules, said through
  views.)

### Text: `str` and `String`

| you write | what it is |
|---|---|
| `str` | a view of text, `{bytes: Slice(u8)}`: borrowed like a slice; a string literal is one, over immortal read-only bytes |
| `String` | owned, growable text, `{ptr, len, cap}` in `Vec(T)`'s order: grows and frees through the allocator it stores, moves, `clone()` is explicit |

- UTF-8 by convention: not checked when made, so a file's bytes are text with no conversion (section 2, "Strings"). `s.len` is the length in
  bytes; iterating gives `char`s, and a bad byte reads as U+FFFD.
- `str` is the default type of a string literal (`StringLiteralType`, section 5) and what a function takes (`parse :: fn(src: str)`); an owner
  stores `String`. A `String` converts to a `str` at a call argument, a view `from` it, so it stays borrowed while the view is used.
- `String` is not made from a literal: that would allocate and copy at run time, which a literal hook can't (it is a pure comptime
  function). `String.from("abc")` says it. There is no `+`: `"{a}{b}"` with a `String` expected is the explicit form.
- An empty `String.new()` stores `context.allocator` and allocates nothing: its pointer is dangling but non-null, so its view is valid with no branch.
- `str` is core's (`core/str.dk`), `String` std's (`std/string.dk`); small-string storage is a later change of layout, not of the API.

### Containers written in the language (a sketch)

```text
Array :: struct($T: type) { ptr: Ptr(T), len: usize, cap: usize, alloc: Dyn(Allocator) }    // owns its buffer: not Copy

extend Vec($T) {
    push :: fn(inout self, x: move T, at: Loc = #loc) {
        if self.len == self.cap { self.grow(at = at) }               // through `self.alloc`: the allocator that made the buffer
        unsafe { self.ptr.add(self.len).write(move x) }             // x moves into the slot
        self.len += 1
    }
    index :: fn(self, i: usize, at: Loc = #loc) -> in T {
        if i >= self.len { panic("index {i} out of bounds", at = at) }
        return unsafe { self.ptr.add(i).* }
    }
    asSlice :: fn(self) -> in Slice(T) = unsafe { .{ ptr = self.ptr, len = self.len } }   // a view whose source is `self`
}
extend Vec($T) {
    @drop
    drop :: fn(move self) {
        for i in 0..self.len { _ = unsafe { self.ptr.add(i).read() } }        // moving out then letting go drops the element
        if self.cap > 0 { self.alloc.free(self.ptr.cast(u8), self.cap * sizeOf(T), Align.of(T)) }
    }
}

Box :: struct($T: type): ~Move { ptr: Ptr(T), alloc: Dyn(Allocator) }              // one owned address-pinned heap value
extend Box($T) {
    new :: fn(x: move T, at: Loc = #loc) -> Self {
        if context.allocator.alloc(sizeOf(T), Align.of(T), at = at) is .some(p) {
            unsafe { p.cast(T).write(move x) }
            return .{ ptr = p.cast(T), alloc = context.allocator }
        }
        panic("out of memory", at = at)
    }
    intoInner :: fn(move self) -> T {
        v := unsafe { self.ptr.read() }
        self.alloc.free(self.ptr.cast(u8), sizeOf(T), Align.of(T))
        forget(self)
        return v
    }
}
extend Box($T): Deref {
    deref :: fn($m self) -> m T where m != .move = unsafe { self.ptr.* }        // safe auto-deref via `Deref`
}
extend Box($T) {
    @drop
    drop :: fn(move self) {
        _ = unsafe { self.ptr.read() }
        self.alloc.free(self.ptr.cast(u8), sizeOf(T), Align.of(T))
    }
}

Handle :: struct($T: type): Copy { index: u32, gen: u32 }    // plain data: no pointer
Slot   :: struct($T: type) { gen: u32, value: Option(T) }
Pool   :: struct($T: type) { slots: Vec(Slot(T)), free: Vec(u32) }
extend Pool($T) {
    insert :: fn(inout self, x: move T) -> Handle(T) { ... }
    get    :: fn(self, h: Handle(T)) -> Option(in T) { ... }         // a stale handle is `none`, never undefined behavior
    remove :: fn(inout self, h: Handle(T)) -> Option(T) { ... }
}
```
- Unsafe is confined to a handful of one-line blocks, each tied to an invariant (`len <= cap`, slots below `len` are
  initialized). `Handle` holds no pointer, so a stored handle can't dangle in memory, only go stale, and the generation
  detects that; trees and graphs are `Handle` links in a `Pool`.
- Needs from the language: the allocator interface (`allocator.dk`: `alloc`, `resize`, `free` through `context.allocator` when a container is made and its stored `alloc` after,
  over the runtime's `sysAlloc`, `sysRealloc`, `sysFree`; the VM tracks every block), raw pointer methods `add`, `read`, `write` (all unsafe), `forget` (consumed without a drop), and the safe `Ptr.dangling()`: non-null
  and aligned to `T`, never read through, for an empty container (`ptr = .dangling()`, the type from the field).
- **Drop (built)** is a function marked `@drop`, so its name is free (`close`, `release`, `deinit`, `drop`):
  ```text
  extend File {
      @drop
      close :: fn(move self) { sys_close(self.fd) }
  }
  ```
  One per type; the signature is `fn(move self)` with no other parameter; it is declared in the type's own module (or package), so no other
  module can give a type a destructor. All Dark `@drop` placement happens in one unified frontend pass (`desugar/drops.rs`) using **last-use
  destruction**:
  - Live owned locals and `move` parameters are dropped immediately after their **last use** (and the last use of any borrow, view, pointer,
    or closure derived from them). When multiple values die at the same point, they drop in reverse creation order (LIFO).
  - On `if` / `match` branches, a value live on only one arm is dropped at the entry of the other arm (before subsequent statements).
  - Outer values used inside a loop stay live across every iteration and drop right after the loop finishes; locals declared inside a loop body
    drop at their last use per iteration (and before `break` / `continue` when still live).
  - Reassignment `x = next(x.id)` evaluates the RHS first, drops the old `x`, then stores the new value; partial field assignment `w.a = v`
    drops the old field first.
  - Dynamic drop flags (`i1` stack slots, folded away by LLVM when static) ensure conditionally moved values never double-drop.
  - A function type says which arguments it takes: `fn(move String)` gets ownership and frees it, `fn(String)` borrows.
    The two are different types, so a function that takes its argument can't stand where a borrowing one is wanted. A
    closure written where `fn(move T)` is wanted owns that parameter, whether or not it writes `move`.
  - Calling `f.close()` or `core.mem.drop(move f)` moves `f` and runs its destructor immediately; `core.mem.forget(move f)` moves `f` without
    running its destructor.
  - Drop placement lives exclusively in the frontend (`desugar/drops.rs`); DIL's `ownership` / `verify-ownership` pass is a pure read-only verifier.
- **Recursive drop glue (built).** For every type where `needsDrop(T)` holds, the compiler synthesizes recursive drop glue:
  - structs run their own `@drop` (if any) first, then drop each owned droppable field in reverse declaration order;
  - enums dispatch on their active variant (across all layouts including `Niche`, `Tagged`, `TaggedFlat`) and drop its payload fields;
  - tuples and `FixedArray(T, N)` / raw arrays drop their droppable elements.
  `mem.dropFn(T)` is this recursive glue (or `.none` when `!needsDrop(T)`); the glue is not part of `TypeInfo`, whose records are data only, so `Box(T)` and `Any` automatically run nested field/enum/array
  destructors without extra user code.
- **Linear types via `@drop(.explicit, message?)` (built).** Annotate one or more `move self` consuming methods in `T`'s defining file with
  `@drop(.explicit)` or `@drop(.explicit, "...")` to forbid implicit dropping (consistent with `@drop`, it is placed on the dropping method(s),
  not on the `struct`/`enum` declaration):
  ```text
  Tx :: struct { id: i64 }

  extend Tx {
      @drop(.explicit, "commit pending changes")
      commit   :: fn(move self) -> i64 = self.id

      @drop(.explicit, "discard pending changes")
      rollback :: fn(move self) { ... }
  }
  ```
  Rules and diagnostics:
  - **Copy, `~Copy`, `Move`, `~Move`, and `Clone`**: plain `struct`s and `enum`s are **structurally `Copy` and `Move` by default** whenever they do not opt out via
    `: ~Copy` (`Token :: struct: ~Copy { ... }`, `State :: enum: u8, ~Copy { ... }`) or `: ~Move` (`Node :: struct: ~Move { ... }`), do not declare `@drop` / `@drop(.explicit)`,
    have no `inout` field, and all owned fields / variant payloads are `Copy`. Use `: Copy`
    to assert copyability at compile time (`E341` on invalid clauses, non-`Copy` fields, `Copy`+`~Copy` or `Move`+`~Move` conflicts; `E323` on
    `Copy`+`~Move`). The `core` prelude exports `Copy` (`where Copy(T)`), `Move` (`where Move(T)`), and `Clone` (`clone :: fn(self) -> Self`, with an
    automatic blanket implementation for all `Copy` types and explicit opt-in for `@drop` / `~Copy` types).
  - `@drop` and `@drop(.explicit)` are only valid on `move self` methods inside `extend T` in `T`'s defining file, are mutually exclusive, and
    cannot be combined with `: Copy` (`E337`). Regular `@drop` takes only `move self` and returns `()`; `@drop(.explicit)` allows extra
    parameters (e.g. `deinit(move self, inout alloc: some Allocator)`) and return values.
  - Only methods marked `@drop(.explicit)` (plus `core.mem.forget`) discharge `Self`'s own linear obligation; ordinary `move self` helpers must
    still consume `self`, and any linear *fields* of `Self` must still be consumed inside `@drop` / `@drop(.explicit)` method bodies.
  - Leaving a linear value unconsumed at scope exit, early `return`/`break`/`continue`, overwriting it (`tx = ...`), discarding it (`_ = tx` or
    unused temporary), or ignoring a linear payload with `_` in `match` is a compile-time error (`E338`; `E339` for consuming on only one branch
    of an `if`/`match`; `E340` for duplicate deferred drops) that automatically aggregates all visible `@drop(.explicit)` method signatures and
    optional messages (and hides `@private` dropper names while surfacing their custom guidance message).
  - Linearity propagates transitively through owned struct fields, enum payloads, tuples, and non-empty fixed arrays; individual linear fields
    of plain wrapper structs/tuples can be consumed directly (`p.tx.commit()`, `pair.0.commit()`), and linearity is discharged when wrapped in an
    automatic `@drop` RAII guard.
  - Generic functions and containers (e.g. `Option(Tx)`, `Result(Tx, E)`, `id(Tx, tx)`) work with linear types with zero extra bounds via
    monomorphized linear checking: instantiating a generic that implicitly drops `T` is rejected at compile time.
- **`Drop` and `needsDrop`.** The trait `Drop :: fn.trait(r: Requires($T)) { r.hasDrop() }` (section 20) holds when `T` has its own `@drop`;
  `needsDrop(T)` (a comptime function, not a trait) holds when dropping a `T` does anything, its own `@drop` or a field's, so a container skips
  the loop over its elements with `#if needsDrop(T)`. A type can't be both `Copy` and `Drop` (or `@drop(.explicit)`).

### The context and allocators

Design. Built so far: an `fn.ir`'s context parameter (below), the hidden argument, and `context` with its block-local
assignment (one that is no statement of a block, a bare `match` arm, is a block of its own; at compile time the current context is a cell of the compiler's), the
declarations of `context` and `fork` in the library (`std/context.dk`, which explains what the compiler makes of them), and
`@contextless` functions, C functions among them: "needs a context" means reading it, itself or through what it calls, a call
through a value included. A `@contextless fn(...)` type is called without a context; a `@contextless` function or a closure literal wanted as one makes a value of
it, and only a function named outright goes into a plain `fn` slot. A pointer to the context is a raw pointer: one that
outlives its block is not reported, as with `Ptr.of` of any local. The missing-context error (E357) is reported by `--run`,
builds, `--check` and the editor. The library's containers take
`context.allocator` when they are made.

The context exists so that the allocator, the logger and the like can be **overridden for a whole call tree**, library code included,
as easily as in Odin. It is kept small: no lifetimes or provenance for owners, and no fields added by libraries. Its behaviour is
written in the library (`std/context.dk`), where it can be read; the compiler only passes it along and notices an assignment.

```text
/// What every Dark function is given, as a hidden last argument.
@compiler(Context)
Context :: struct {
    allocator:    Dyn(Allocator),
    temp:         Dyn(Allocator),     // scratch
    logger:       Logger,
    panicHandler: PanicFn,
    user:         UserData,           // user data, below
}

/// The current context. Assigning to it, or to a field of it, first gives the block its own with `fork`.
@compiler(Context.current)
context: Context

/// How a block's own context is made from the one it had.
@compiler(Context.fork)
fork :: fn(from: in Context) -> Context = from

extend Context {
    @contextless default :: fn() -> Self { ... }               // the system heap, the default logger and panic handler
    asUserData :: fn(inout self) -> Ptr(u8)                    // to hand to a C library with a callback
    @contextless fromUserData :: fn(data: Ptr(u8)) -> Self     // and back
}
```

`context` is not a keyword: it is a name of the prelude, marked for the compiler.

- **Every `fn` has the context**, as a hidden last argument, whatever its body does, so the ABI never depends on a body; it is removed
  from a private function that does not use it. A function type includes it: `fn(Event)` takes the context.
- **Contextless** are C functions (`@import`, and `@export` with `cc = .c`), an `fn.ir` without a context parameter, and a `fn` marked
  `@contextless` (a signal handler, a callback, an allocator's own functions, which would otherwise call themselves through
  `context.allocator`). A `@contextless fn(Event)` is its own type: a `@contextless` function named where a
  `fn(Event)` is expected is wrapped in an adapter. A value already of that type is not converted, nor is the other way.
- **An assignment makes the block's own copy** and lasts to the end of that block, any block, an `if` or a loop body included. A caller
  never sees it, and nothing is restored by hand. There is no `with` form. The copy is shallow. A pointer to the context
  (`Ptr.of(context)`) writes through to what it points at without a copy, and must not outlive the block (not checked, as for any raw pointer).
  ```text
  work :: fn() {
      context.allocator = &a          // work's own: its caller does not see it
      g()                             // sees a
      {
          context.allocator = &b      // this block's
          g()                         // sees b
      }
      g()                             // sees a
  }
  ```
- **A contextless function has no context until it assigns one**, a whole one. Until then, using `context` or calling what needs it is
  an error; the assignment holds to the end of its block, so one inside an `if` gives nothing to the code after it. Whatever builds a
  context is itself `@contextless`, the default allocator's functions included.
  ```text
  @export(cc = .c)
  onEvent :: fn(data: Ptr(u8)) {
      context = Context.fromUserData(data)     // or Context.default()
      process()
  }
  ```
  A context behind a `Ptr(u8)` lives as long as the frame it was made in: for a callback that outlives it, copy the context to the heap.
- **Globals at the end of a program.** `std.start` runs `init`, then `main`, then `deinit`, which drops what the program's own
  globals own, the last declared first. A `@threadLocal` global and a library's are left, and `process.exit` or a panic
  drops none. A global is never moved from.
- **The first context** is `Context.default()`, made by `std.start` before `main` (and by the compiler for `#run` and `--run`). `main`
  changes it for the whole program by assigning it.
- **An `fn.ir` receives it where it asks:** a parameter of type `Ptr(Context)`, named `%ctx` by convention, which must be its **last**
  (E355; at most one, E354). It travels in the context register (`swiftself`); a plain `fn`'s hidden argument is an ordinary pointer
  until every indirect call marks the register too. A `Ptr(Context)` in a plain `fn` or a C function is ordinary data. It can't be called
  where there is no context (E356). *Built:* the parameter, its errors, and E356 in any C function; *not built:* leaving the argument
  out at the call, so that the current context is passed. Today it is written.
  ```text
  current :: fn.ir(%ctx: Ptr(Context)) -> Ptr(Context) {
      func.return %ctx : !llvm.ptr
  }
  ```
- **A container stores its allocator.** It takes `context.allocator` when it is made and grows, frees and is dropped through the one it
  stored, whatever `context` says by then:
  ```text
  v := Vec(i32).new()          // the heap
  {
      context.allocator = &arena
      v.push(1)                  // grows in the heap
      w := Vec(i32).new()      // made in the arena
  }                              // context.allocator is the heap again
  ```
- **User data is a chain of views** (`context.user`), newest first, each link a local of the block that added it, so it needs no
  heap and ends with that block. A library adds a value without hiding the ones below it:
  ```text
  UserData :: struct { value: Option(AnyView), next: Option(Ptr(UserData)) }
  extend UserData {
      with :: fn(inout self, value: AnyView) -> UserData    // value in front of self
      find :: fn(in self, $T: type) -> Option(T)            // the newest value of type T, or none
  }

  info := RequestInfo.{ id = req.id }
  prev := context.user
  context.user = prev.with(AnyView.of(info))
  ...
  context.user.find(RequestInfo)
  ```
  Values are found by type, so two libraries use their own struct types, and a later value of one type hides an earlier. The
  view is made by the caller, and `with` is called on a local holding the chain, since a link points at the value and at the
  link before it: a temporary or `context.user` itself in their place is not reported (a link that points at itself panics
  in `find`). `context.asUserData()` and `Context.fromUserData(data)` carry the context through a C callback.
- **Logging and panics** are the context's: `context.logger` (a `write` function and a minimum `level`; `debug`, `info`, `warn`,
  `error`) and `context.panicHandler`, which `panic` runs before its report. The handler is taken out of the context while it
  runs, so one that panics is not run again; a contextless function's panic runs none, and neither do the checks the compiler
  inserts (bounds, overflow, `assert`).
- **`@borrows(...)` is for views only** (section 26, returned views). An owner carries no provenance.
- **What is not checked:** that an arena outlives the containers made in it, or a global or another thread's use of them. Using one after
  its arena is gone is undefined, as with raw pointers. A debug-build check in the allocators can be added later without changing the
  language.

## 27. Unsafe and pointers

Status: the block and function forms are decided; the rest is *proposed*.

- **Raw pointers** `Ptr(T)` (non-null) and `Option(Ptr(T))` (nullable, so C-compatible: open, as niches are not taken by default, whether it is
  `?` of a `packed` pointer or a nullable pointer type of its own) are library types over
  `!llvm.ptr`. `Ptr.of(x)` makes one from a place; `p.cast(T)` is the same address as a `Ptr(T)`. They
  carry no ownership. `p.*` is the dereference (Zig's): a postfix operator whose result is an `inout` view, so `p.* = v` works and it
  chains left to right (`p.*.field`, `p.add(1).*`); pointer arithmetic is
  `fn.op` overloads on `Ptr`. `&x` is only the call-site marker for mutable arguments (section 26), never a reference or an address, and it stays the bitwise operator elsewhere.
- **What needs `unsafe`**: dereference (also `p.x` through a pointer, `p[i]`, `load`, `store`), arithmetic that can leave the
  object (`p + n`, `fromAddr`; the wrapping forms and `addr()` are safe), calling an `@unsafe` function or an `@import`
  function, reinterpretation to a type with invalid values or reading a variant the tag doesn't name, unchecked operations
  (`uncheckedAdd`, `assume`, `unreachable`), moving a pinned type and forging a view's source. Creating a pointer,
  comparing, `isNull` and casts between pointer types are safe.
- **Forms.** `unsafe { ... }` is a compiler-known block. `@unsafe` on a function makes callers call it inside an unsafe context (`unsafe { ... }` or another `@unsafe` function), and the **body of an `@unsafe` function is itself an unsafe context** (no redundant `unsafe { ... }` wrapper is required inside). `fn.ir`, `#ir` and `asm.block` are unsafe contexts by themselves; a safe function may wrap them and the author
  vouches for the interface.
- **Auto-deref and `Deref` (built).** Both `p.*` and auto-deref (member access, method calls, and indexing up to 8 steps;
  own members first, then pointee members) are driven uniformly by `@explicit Deref($mode: Access = .in, $safety: Safety = .safe)`
  in `core.deref`. `Ptr(T)` is an ordinary `@unsafe` implementor (`@unsafe deref :: fn(in self) -> _ T`), so dereferencing or
  auto-derefing a raw pointer requires `unsafe` and never coerces implicitly at call sites. Safe smart pointers (`Box`, guards,
  handles) implement `extend T: Deref` with a safe `deref` (`in self -> in Target`, `$m self -> m Target where m != .move`, or
  `_ self -> _ Target` including `.move`), supporting `.*`, auto-deref, and safe call-site deref coercion without `unsafe`.
  Not for `Option(Ptr(T))` (unwrap first) or assignment to the pointer itself; `p.add(n)` calls `Ptr`'s method while `p.*.add`
  reaches the pointee's.
- **Checked while it runs in the VM.** Unsafe code run at compile time or in a debug run goes through the VM's memory
  checks (bounds, use after free, uninitialized reads, leak reports with stacks); unsafe means "not proved", not "never
  caught".
- **Undefined behavior** (a short list, because the IR passes hints to LLVM): data races, dereferencing an invalid or
  misaligned pointer, two live exclusive accesses reached through raw pointers (violating `inout`, which exports
  `noalias`), an invalid value, reaching `unreachable`, and an unchecked operation that violates its stated condition.
- **Safety contracts** that structure can't establish (`Zeroable`, "safe to share across threads") are `@explicit @unsafe`
  traits: declared by the type's author with `extend T: Trait { }`, never derived structurally.
- **Volatile access** is two pointer operations, not a type qualifier: `unsafe { p.readVolatile() }` and `unsafe { p.writeVolatile(v) }` are
  `llvm.load %p {volatile}` and `llvm.store %v, %p {volatile}`. Each one happens, in the order written: no pass removes, merges, hoists or
  reorders it against another volatile access (the IR's guarantee). For a register layout the stdlib wraps them, so code that has the pointer
  needs no `unsafe` per access:
  ```text
  @repr(transparent) Volatile :: struct($T: type) { raw: T }
  extend Volatile($T) {
      get :: fn(self) -> T = unsafe { Ptr.of(self.raw).readVolatile() }
      set :: fn(inout self, v: T) { unsafe { Ptr.of(self.raw).writeVolatile(v) } }
  }

  @repr(c) Uart :: struct { data: Volatile(u32), status: Volatile(u32) }
  uart := unsafe { Ptr(Uart).fromAddr(0x4000_1000) }      // the one unsafe step: trusting the address
  while uart.status.get() & 1 == 0 { }                       // every read happens; none is merged or hoisted
  uart.data.set(c.to(u32))
  ```
  Volatile is for memory a device or another agent outside the program changes (memory-mapped registers, DMA buffers). It is **not** for
  threads: it neither orders accesses between threads nor makes them atomic, so a flag shared with a thread or a signal handler needs atomics
  (not designed yet). Keeping a benchmark's value from being optimized away is a separate tool, `blackBox(x)` (an empty `asm.block ... volatile`),
  not a volatile access. C's `volatile T` (every access to a type, spreading through pointers) and Zig's `*volatile T` (a third pointer kind)
  were not taken: `Volatile(T)` gives the same effect as a library type.
- **Tooling and policy**: an unsafe report per package; the build script can forbid language `unsafe` in an external package
  (`w.forbidUnsafe(pkg)`). The permission capability that gates asm and ffi at compile time is renamed `native` (section 23)
  so the two meanings stop sharing a word.
- **Operator lexing for pointers** (proposed): in a prefix position an operator run that is not declared is split into the
  longest declared prefix operators from the left, so `**p` and `&&x` work (a declared `**` still wins). And an operator
  with no space on its left and an immediately following `.` is postfix (Swift's rule), so `x?.y` and `p^.x`-style
  spellings work; this corrects the earlier claim that `x?.y` needed nothing special.

## 28. Definition-time errors

- An entry form's first item isn't a literal token.
- A quoted token lexes as more than one token.
- An identifier item has no kind (help: quote it to match the token).
- A token item has a kind other than `.token`.
- An unknown or inapplicable attribute (the message lists the valid ones for that target); a value directive used as an
  attribute, or the reverse.
- A bodiless `fn` without `@compiler`.
- `@compiler` or another restricted name outside the compiler tree.
- A bound type where some members lack `@compiler`, members with different owners, an inline union in a bound field, a
  path that doesn't resolve (did-you-mean), a duplicate mapping, a kind mismatch (variant versus field versus function).
- Ambiguity: two forms match the same input at equal specificity (names both).
- Left recursion in a sub-pattern, or recursion among forms.
- A capture is unused (use `_` to drop it).
- Leading dot with an ambiguous or missing expected type.
- A compile-time-only type reaches runtime code or an IR signature (names the chain).
- An inline-IR snippet defines a name that clashes with a visible variable.
- Generics: a second `$T` for a bound name; a binder with the same name as a parameter; a binder that can't be
  inferred (names the three fixes); a conflict between named, argument and expected-type sources; a trait used as a
  field type; `.Type` on a call or a non-path; `Type` or `Info` declared as a member name (write `` `Type` ``); a mixed trait and type `|` or `&`.
- Traits and extensions: a trait function that is not pure; a bound failing at definition or instantiation (names the
  missing member and a similar one); two visible extensions defining the same member (names both); a stored field in
  `extend`.
- Calls: a field and a function of the same name (warning); `a.f` without a call.
- Traits and `dyn`: `Dyn(Tr)` of a trait whose collection stopped early (names the step) or with a member that isn't
  object safe (names it); a registration call outside `fn.trait`; a trait that is not pure.
- Numbers: a literal that doesn't fit its type; an integer vector of a lane count with no layout (not a power of two in
  memory); a mixed-signedness operator; an implicit conversion.
- Modes and views: use after `move`; a `move` out of a borrowed parameter or a slice element; a borrow still live at a
  conflicting access (`push` while a slice of the array is used later); a returned view with no single source; a view stored
  in owned data; moving or copying a `~Move` type; `: Copy` together with `~Move` or `@drop`; a missing `&` or `move` marker
  at a call, or one where the parameter doesn't take it.
- Unsafe: an unsafe operation outside an `unsafe` block or an unsafe context; calling an `@unsafe` function without a block;
  `unsafe` in a package the build script forbids it for; a safety-contract trait satisfied without a declaration.
- Traits: an `extend T: Trait` block with missing or mismatched members (lists them all, with a stub); an `@explicit` trait
  satisfied structurally or by an orphan declaration; a provided member whose name clashes with a different signature.
- Asm: device assembly (`ptx`, `amdgcn`) in a host function (E191, "this is device assembly and the code is for the host").
- Operators: a second `@operator` for the same (token, fixity); a declaration of a compiler-owned token; an infix
  declaration without a group; an overload without a visible matching declaration; an undeclared fixity for the
  whitespace around a token (strict, no fallback); a chained non-associative comparison; an unknown operator (suggests
  `use.syntax`).
- Trust: a syntax import of a package not on the trusted list written implicitly; an effect not covered by the
  package's grant (names the chain); `asm` or `ffi` without the `.all` grant; a dependency editing the trusted list.
- Each needs an E-code in `errors.rs`, a short structured message and a help, in the project's diagnostics style.
  Unmapped compiler members are a warning.

## 29. Rejected or removed along the way

Context (section 26): a `with allocator = &a { ... }` form; changing the context is an assignment in a block (`{ context.allocator = &a; ... }`),
which already does it, so a second spelling would only duplicate it. Static provenance for owners (`from(ctx)`, `from(p.ctx)`, a
context per owner instead of a stored allocator): sound and free of storage, but too much for a user to read and write. Context fields
added by libraries (registration, composed structs, typed keys): `context.user` does the job with no layout to agree on.

Source locations (section 45): `expr@loc(name)` for a capture (`@` is an attribute and `name@` a label), `expr~name` (`~` is an operator),
`expr at name` (`at` is a common name), and `#mark(name, expr)` as the only form (it wraps the expression it marks); Rust's
`#[track_caller]`, which forwards the caller's place implicitly (an explicit `at: Loc = #loc` shows it in the signature).

Hoisting (a definition visible above itself) and a pre-pass that collects all syntax first (item extents need the
grammar, so it would parse twice); `use` lines first; a recursive-descent parser (cannot pause); stackful coroutines
(a dependency); the DIL event-log builder for the new tree; a separate AST; self-referencing forms in v1.

Imports: a manifest file (declared dependencies in code instead; a library's `package.dk` is code, not a
manifest, section 15); one module
per directory scanned eagerly (a pasted file would be parsed twice); per-file imports of sibling files; `pub use`,
`@pub` and any re-export (public aliases for names; forms are never handed on); per-form selection; `use.paste`,
`use.load` and `include` (replaced by `@paste` with modes); implicit syntax activation for packages other than the
stdlib (an explicit syntax import, or a build-script grant); cycles between units; several versions of a package in
one build; Zig-style imports as expressions (a syntax import must be static). The allowed list dropped earlier
returns only as the build script's per-package syntax grant.

Generics and calls: `<T>` brackets (and their `>>` splitting) in this language, `$T` on every use, `T: bound` with the
colon, `$T.(A | B)` bounds, `impl` conformance blocks and nominal traits, a separate `typeof(a)` function (`.Type`
instead), free-function-only extension (kept as the scoped `extend` block). Operators: a first definition that declares
a token, `@group` on functions, `@lazy` on parameters, user-defined groups in v1, a fallback when the whitespace asks
for an undeclared fixity, word operators, redefining a declared (token, fixity), operator overloading
without a visible declaration. Trust: a special case for the stdlib's syntax (the trusted list instead), permissions for
the user's own project.

Spelling: the separate layout attributes `@transparent`, `@packed`, `@reorder` and putting representation words in parentheses
after the keyword (`struct(transparent)`, `enum(c, u8)`) — layout uses `@repr(...)`, enum tags use `enum: u8`, opaque types use `struct.opaque`, and `(...)` is reserved for generic parameters; a niche word, whether `enum(niche)`, `@niche` or an IR `struct(niche)` (`@repr(packed)` asks for it, section 4), and an explicit set of excluded values (`{0}`, `Without`: ranges only); an implicit `builtin` (`builtin :: use @compiler(builtin)`).
Calls: automatic currying (`f(a)` with arguments missing as a function; a partial is written `f(a, ..)`, section 21); `...` as the partial's rest marker (`..`, with `(..)` for the full range); a bound method without a call (`a.add`; `a.add(..)`).
Ownership and pointers: the keywords `inout x` and `out x` as call-site markers (`&x`), and modes in front of the parameter name
(`inout x: T`; they are in front of the type); first-class references (`&T`, `&inout T`) with lifetimes, elision and `from` clauses (replaced by modes,
projections and contagious view types; `@borrows(...)` on a returned view (section 26) is a different thing and is kept); `own` as the mode word (`move`); `&x` as
raw address-of (`Ptr.of`); C's prefix `*p` and Pascal's postfix `^` as the deref (`p.*`, Zig's, chains without parentheses); auto-deref of raw pointers outside `unsafe`; a
separate mutable slice type; the permission capability named `unsafe` (`native`).
Traits: nominal-only traits and structural-only traits (the hybrid: structural satisfaction, the optional `extend T: Trait`
declaration, `@explicit` where it must be declared); linking operators to traits (`trait:` on `@operator`); a trait record
at run time and any trait question on an `Any` (skipped for now).

Layout: a union of tag-first variants as the default enum layout, and a niche taken automatically (plain fields are the
default, as in Zig; `packed` asks for the niche); bit-packing a record that holds self-relative pointers (a packed field has no address).

Traits: separate declarative and predicate tiers (one builder body with Check and Collect modes instead); a chained
builder with `.end()`; `impl` conformance. Dynamic dispatch: a vtable pointer inside the object (a fat pointer instead);
`a: Trait` as a field type. Numbers: a separate `Simd` wrapper type (the lane count is a parameter of the integer types);
`vector<1xT>` for a scalar (the lane count 1 is the scalar); a width limit for vectors of wide integers (the VM and the
JIT agree on them); `isApp`-style name tests (constructor and arguments in the type info).

Native plugins and `dlopen`; generated Rust for the matcher; `macro`, `infix`, `prefix` and `elab` as separate forms;
`$name:kind` captures and `$(...)*` repetition; `__builtin_` names; implicit modules, the prelude, `no_implicit`,
`pub(global)` and an allowed list; the `form` and `shape` keywords; `fn.private` as a flavour; the flags group in
parentheses (`fn(private)(...)`) and the lookahead rule it needed; `@define`; `@Path` after names and type-level
`@Parser`; `mirror(...)`, layout-identical mirrors and by-name default mapping; `fn.extern`; recursive or pointer-based
`Kind`; `list(...)` and `Set` in the model; `|` and `?` as item-position syntax (now `.oneOf`, `.opt`); operator
overloading in v1.

Enums: two variants with one value (the second name is an alias, a constant); `= X` on a variant with a payload (a payload enum's tags
are the compiler's); `as` from an integer to an enum (it can fail: `E.from(n)`); `enum(T, flags)` as a representation word (a library function instead, section 40); PascalCase
variants (Swift's lowerCamelCase).

Compile-time code: `@f` for user transforms (`@` is the compiler's); a separate `Decl` view of a declaration (type information is the
description); editing a declaration or a function body in place (a new value is built instead); `@ident(x)` (the backtick and `Ident.make`);
unhygienic quotes by default; level syntax for nested quotes; a prefix `#f` (it would compete with forms) and a trailing `with f` or `|> f`.

Closures: Swift's `{ a, b in ... }` and Kotlin's `{ a, b -> ... }` (decided only at `in` or `->`); the implicit `it` (`$0` instead); capture
lists, Swift's or C++'s (Rust's inference and `move`); a `[...]` list after `{` (it could be an array literal).

Loop tuning: the split on the iterable (`(0..n).grain(4096)`, rayon's style: it would type-check where it means nothing); arguments on the
variant (`for.parallel(grain = n) (i, j) in ...`, where `(` is also a tuple pattern); `@unroll` and `@vectorize` attributes (the `with` clause
instead); a `@comptime` attribute, on a field or a type (a field known at compile time is written `$name`; a type is `struct.comptime`, section 4); `$Name` for a compile-time-only type (`$T` already introduces a generic in a type position); an `as` cast operator (`p as *T` needed
parentheses to go on: `(p as *T).write(x)`), replaced by the types' own methods `p.cast(T)` and `e.tag()` (section 24).

Errors: exceptions and unwinding; Swift's `throws`, `try` and `rethrows` as the surface (`Result(T, never)` is `T` instead); `T | E` as the whole result
(it collapses when `T` is `E`); type sugar (`?T`, `T ! E`, `[]T`, `[..]T`, `[N]T`, `[2, 3]T`, `[K: V]`, `*T`, `dyn T`): a type is written
by its name (`Option(T)`, `Result(T, E)`, ...), so the parser has no type grammar (section 5); inferred error sets (Zig's: a signature says its errors); a user conversion hook at `?` (Rust's `From`).

Effects: a language effect system, effect rows and handlers (Koka, OCaml 5, Unison); the facts are inferred into IR attributes instead
(section 43). Compile time: `#{ }` as a run form (`#run` instead); `#( )` for run and splice and `#{ }` for a quote (one spelling changed
meaning inside a quote: `#run`, `#insert( )` and `#code { }` instead, section 40).

Line ends and jumps: a required `;`; semicolon insertion in the lexer (Go's: it can't see what a form expects, and forbids a leading `.` or
`else`); unary `+`, `++` and `--`; `return`, `break`, `continue` and `defer` as stdlib forms (a line end decides their values); `return@name`
(a labeled block and `break@name`); Go's `defer`, which evaluates its arguments early.

## 30. Open

1. ~~The name of the marker attribute~~: decided, no attribute: compile-time-only types are inferred from the compiler's opaque roots, and the optional `comptime` variant (`struct.comptime`) makes a root (section 4).
2. Imports (decided in sections 6 and 15; open parts): the spelling of the build-script grant (`w.trustSyntax`); the
   entry file name (`module.dk`); (decided 2026-11-30: `use.syntax path` imports one module's forms, `name :: use.syntax
   path` namespaces them, and it blocks the parse;) the lock API (`lock`); `Source :: struct { name: String, text: String }` in the stdlib. The `@paste` name and its modes
   (`.module`, `.code`, `.string`, `.bytes`) are kept.
3. The home of `int(N)` and the `allow(...)` spelling in flavours (generics spelling is decided in section 19; the
   standalone comptime value parameter `$N: UInt` is a placeholder).
4. Decided: the inline-IR result terminator is `scf.yield` (section 8).
5. How variadic arguments and literals map to library types (a compiler-called hook, as in Swift's literal protocols).
6. Whether `fn.ir` stays open or is gated.
7. Dotted names: decided in section 3 (a dotted name is a variant of any construct).
8. The exact binding rule for generic library types (`Optional`, `Array`), and the module layout of the `builtin`
   declarations.
9. The registry path names in section 10 (placeholders), and whether `Syntax.build` binds to a function id or a
   compiled-body handle.
10. The benchmark gates in section 13, and whether op-run compression or a matcher JIT are ever needed.
11. Operators (section 22): compound assignment waits for the ownership design; passing an operator as a function value is deferred; user-defined
    precedence groups are later.
12. Section 16 to 18 numbers to measure: node size, frame size, overlay compaction threshold, the early grammar publish.
13. Self-referencing forms (recursive user shapes) after v1, if builtin kinds prove too limiting.
14. Trust (section 23): (decided 2026-11-30: a trusted package's forms are active in every later package with no `use`,
    and its own files import them with `use.syntax`;) the grant API; the contained-boundary attribute for
    `.all` packages; the stdlib's default grant.
15. Receiver modes (own, borrow, mut) for `self` and for UFCS calls, with the ownership design; a lexer test for
    `4.add(1)`.
16. Trait details: the registration method names (`method`, `function`, `field`, `assocType`, `op`, `extends`,
    `require`), the shape of the `Requires`/`Trait` value, and whether `extend` may add associated constants to a type
    from a foreign package without limits.
17. Dynamic dispatch (section 20): the `static: true` opt-out spelling, multi-trait upcasting (not in v1), the owning box
    (with the ownership design), and the struct-from-fields primitive the compiler tree needs for `VTable(Tr)`.
18. Numbers (section 24): everything marked *proposed* (overflow rules, division and shifts, conversions, literals,
    `usize` over `index`), the comptime-default rule for value parameters, and the spelling of `@typeInfo`.
19. Type information (section 25): the encoding of `extra`, the `match` pattern syntax over a place, the first slice of
    tags, the `gen` shape queries, the blob builder and its `.dilm` facts, run-time trait checks on an `Any` (skipped
    for now; downcast is by identity), and the attribute that leaves a type out of runtime info.
20. Ownership and modes (section 26): the call-site marker rules (explicit `move x` for named values; `&x` marks both `inout` and
    `out` arguments, decided), the exact single-source rule for returned views, `Copy` checking, range
    spelling (decided in section 32: `..`, `..=`), the implicit array-to-slice conversion at call arguments, and the library
    primitives (`alloc`, `realloc`, `free`, `read`, `write`, `forget`, `Ptr.dangling()`).
21. Unsafe and pointers (section 27): the set of unsafe operations, whether `@unsafe` bodies stay non-unsafe contexts, the
    prefix-run splitting and postfix-before-`.` rules, `@deref`, and the `native` rename with `forbidUnsafe`.
22. Traits (section 20): the `extend T: Trait` declaration and `@explicit`, `provide` and the `Name :: trait { ... }` sugar, `r.hasDrop()`
    against a general `r.marked(.drop, signature)` for any attribute-marked function, the spellings of the registration methods, and `x.(field)` for comptime field
    access in generated code.
23. Ranges (section 24): whether `within` on a restricted type that is not one run is an error or a fallback to the base; the checked
    constructor's name (`new`, `tryFrom`); whether the VM asserts the range at construction in every build or only in debug; the library
    overloads that keep a range through an operator; the comptime `nicheOf(T)` and where it lives (the type information, a bit in
    `IntExtra`, and `RangeEntry` for an integer).
24. Closures (section 41): the spelling of `Fn`, `FnMut` and `FnOnce`; an owned erased closure (a `move` closure stored in a field: a box
    over `Dyn(FnOnce)`?); a closure that calls itself.
25. `if` (section 31): the exact-match wrapping rule for an expected `Option(T)`, and the spelling of the builtin node names.
26. Ranges (section 32): whether `step` is signed (a negative step reverses) or `rev()` is the only way back; the names of the iterator
    methods (`step`, `rev`, `take`).
27. Arrays and tensors (section 33): the dynamic-dimension marker (`-1` in `Slice(isize)`, or `none` in `Slice(Option(usize))`); the empty
    literals (`[]`, `[:]`); `m[k]` on a missing key and the default hasher of `Map` (decided in section 33: insertion order); the type of a
    tensor view and its rank; `FixedArray(FixedArray(T, 4), 3)` against `Tensor(T, [3, 4])`.
28. Variadics (section 34): the spread (`...xs`) written always, the shape of `Any`, the static pack (`...args: $Ts`) and its limits (one pack, parameters after it by name only),
    `for` over a pack unrolling, `Tuple(...Ts)`.
29. Constraints (section 35): `require(cond, msg)` and what a message may be (an interpolated string folded at compile time), and the failure listing (the tie-break between
    specializations is decided: C++'s ordering, section 35).
30. Vectors (section 36): whether `Lanes` is a named type or a plain `UInt`; the tile type for two-dimensional scalable vectors (SME);
    the strict sizeless rule for scalable vectors; whether the compiler infers streaming mode or an attribute sets it.
31. `match` (section 37): the type pattern is `T as name` (decided); open are `using #match` for declarations, a `#match` with a run-time guard, the deferred items of section 37 (refutable declarations, bit patterns, enum remainder types) and which of its decisions the first build keeps.
32. Names (sections 2 and 19): whether the camelCase rule for fields, methods, functions, variants and attributes (and PascalCase for types) is a lint or an error
    (raw strings are decided: `#"..."#` and `f#"..."#`, section 2; raw identifiers use Kotlin/Swift backticks `` `name` ``).
33. The context (section 26): when `temp` is reset; what context a new thread starts with; whether a root file may give the first
    context itself (before `main`).
34. Loops (section 38): whether a dependence `for.parallel` can't rule out is an error or a warning; the label as an entry form (a label starts with a name, and an entry form starts with a token).
35. Compile-time code (section 40): how a function that both replaces and adds returns its two results (a pair or a struct); what a `where`
    rejection looks like at the `#[`; whether a `Code` parameter can say what it accepts (an expression of type `T`, checked at the call, not inside the expansion); whether a call
    to a function with a `Code` parameter is marked where it is written (Rust's `assert!`; today only its type and the language server show it); the
    positions that accept an insertion (items, statements, expressions, types, patterns, members); where expansion sits in the scheduler
    (section 17) and the single-pass rule (section 16), what it may depend on, and caching; file access, determinism and fuel (section 23); the
    generated-file layout.
36. Modes on raw pointers (section 7): an owned optional (`move Option(Ptr(u8))`, an allocator's `alloc`) needs `verify-ownership` to take the none path
    of a null check as owning nothing; a `move` result that is a tuple (`resize`'s `move (Ptr(u8), bool)`) is `{own}` on its pointer fields
    (the IR's per-field modes).
37. Errors (section 42): a block handler (`{ ... } catch |e| { ... }`, every `?` in it jumping to the handler); error return traces; the owned
    `Dyn(Error)`; the members of `Error` (`message`, `source`); the `okOr` and `mapErr` names; the spelling and rules of `defer` itself.
38. Function facts (section 43): the attribute names (pure, reads only, allocates, io, suspends, uses the context, may not return), the attribute
    that promises a fact on a library item, and which facts a GPU kernel and `for.parallel` require.
39. Line ends (section 44): whether a dropped operator value is an error or a warning; the exact expected-token handoff from a form to the
    expression parser; how the language server shows where a statement ended.

## 31. Control flow: `if` and `else`

Decided in discussion; the forms below are the stdlib's `fn.syntax` declarations to write (sections 9 and 12), and the `builtin.node.*`
names are placeholders.

```text
if c { ... }
if c { ... } else { ... }
if c { ... } else if d { ... } else { ... }
if x is .some(v) && v > 0 { ... } else { ... }
if x !is .some(v) { return } else { use(v) }

#if c { ... } else #if d { ... } else { ... }          // chosen at compile time
using #if c { ... } else { ... }                       // declarations of the chosen branch join the enclosing scope
```

### Shape

- Braces always, never required parentheses: the body of an `if` is always a block, so there is no dangling `else`. `(c)` is ordinary
  grouping.
- A trailing closure can't stand bare at the top level of a condition (`{` begins the `if` body); parenthesize it if needed (section 30).
  Struct literals (`Point.{ x = 1 }`, `.{ x = 1 }`) use `.{` and need no parentheses in a condition (`if p == Point.{ x = 1 } { }`).
- The condition is `bool`. There is no truthiness: `if n` and `if ptr` are errors (write `n != 0`, `ptr != null`).
- `else` takes a block. `else if` is an arm of the same chain (the next token after `else` decides: `if` starts an arm, `{` the last block), so
  there is no `elif`, and the whole chain is one node: its branches meet at one join block.
- One form is both a statement and an expression. Written in statement position it needs no `;` after its closing brace.

### Value and type

- An `if` is an expression: its value is the value of the chosen block, and a block's value is its last expression. A `;` after the last
  expression discards it and makes the block `()`. A `fn` body takes its value only from `return`; a closure's body is a block whose
  last expression is its value.
- As a value, both branches have the same type, and an `else` is required.
- With no `else`, the type is `()`, and the block must be `()` too (`if c { 5 }` is an error; `if c { 5; }` is fine). This is Rust's rule for
  a statement, and Swift's for a value.
- Where the expected type is `Option(T)` (a declaration, a parameter or a return type), a missing `else` means `none`, and a block of type exactly
  `T` is wrapped in `some`. A block already of type `Option(T)` is not wrapped, and a `never` block stays `never`.
- A block that ends in `return`, `break`, `continue` or a call that returns `never` has type `never`, which converts to any type. In the type
  of an `if`, a `never` branch is ignored; if both are `never`, the `if` is `never` (code after it is unreachable: a warning).

### `is` and `!is`

- `x is p` is a test of `x` against the pattern `p`, in the comparison group, with `!is` as its negation: `a !is b` is `!(a is b)`. Both are
  one token each and neither can be overloaded. (Defined by the compiler for now; a hook for a value on the right can be added later
  without breaking anything.)
- A destructuring pattern (`.some(v)`, `.pair(a, _)`) compiles to a `match`. A value on the right is a literal or constant of a primitive type
  (`==`), a range (a bounds test), or a type (a type test on a union or `dyn` value). Another type is an error that says to use `==` or a pattern. A
  bare new name against a value is an error (it matches everything).
- A binding lives where the test is known to be true:
  - `x is .some(v)`: in the block, and to the right of `&&`.
  - `x !is .some(v)`: in the `else` block, and to the right of `||`.
  - **After a guard:** when the block of `if x !is .some(v)` leaves (it ends in `return`, `break`, `continue` or
    `panic(...)`), `v` is bound for the rest of the enclosing block. Several may be joined with `||`
    (`if a !is .some(x) || b !is .some(y) { return }`), not with `&&`.

```text
if shape !is .rect(w, h) { return -1 }
return w * h
```

  - Not in the other branch, and not through `||` (for `is`), `&&` (for `!is`) or `!`. Using it there is an error that says where it is bound.
- Lowering (`desugar/chain.rs`): a test that binds is a test followed by a `let` in what it guards, so a name is declared
  exactly where it lives. `if o is .some(v) { A } else { B }` is `if o is .some { let v = payload; A } else { B }`, with the
  blocks swapped for `!is`. A `&&` chain nests in one labeled block, which its body leaves, so the `else` is written once. A
  `while` with such a test is a loop left where it fails. After a guard (and a declaration with `else`) the `let`s are in the
  enclosing block; a guard of several `!is` joined by `||` lowers its block once for each.

### Compile-time `#if`

- `#if c { ... } else #if d { ... } else { ... }` has the shape of `if`, with the choice made at compile time. The condition is a
  compile-time `bool`. The chain's `else` is the ordinary keyword.
- Only the chosen branch is analysed. The others must parse; their names aren't resolved and their types aren't checked.
- It is an expression too: its value is the chosen branch's last expression, and, since only one branch survives, the branches may have
  different types. As a value it needs an `else`.
  ```text
  sys :: #if target.os == .linux {
      fn() { ... }
  } else #if target.os == .macos {
      fn() { ... }
  } else {
      fn() { unsupported() }
  }
  ```
- A block is a scope: locals declared in a branch don't outlive it. `using #if ...` instead splices the chosen branch's declarations into the
  enclosing scope (one `using` at the front covers the whole chain; it is allowed at statement and item level and not in an expression, and
  such a branch has no tail value). A scoped `#if` at item level that declares names nothing can use is an error that suggests `using`.

### Labels

```text
outer@ for x in xs {
    for y in ys {
        if y == x { continue@outer }
        if done(y) { break@outer }
    }
}
found := search@ {
    for x in xs { if ok(x) { break@search x } }
    none
}
```

- `name@{` where a body opens labels that loop or block; `break@name` and `continue@name` leave it (section 44). There is no `return@name`: `return` always
  leaves the innermost function or closure.
  The `@` is glued to the name: an `@` directly after an identifier (or after `break`, `continue`, `return`) is a label mark, and an `@` that starts a
  token is an attribute (`@private`).
- `break@name v` leaves a labeled block with the value `v`, and the block's own last expression is one more exit, so all of them have the block's
  type. `break@name`, `continue@name` and `return` have type `never`.
- A label is in scope only inside its construct; an unknown one is an error with a did-you-mean. It is not a value. Leaving a scope by any of these
  runs the drops of what it holds, innermost first.

### Forms

```text
@private elseIf  :: fn.syntax(else, if, c: .expr, body: .block) { builtin.node.elseIf(c, body) }
@private elseEnd :: fn.syntax(else, body: .block) { body }
`if` :: fn.syntax(if, c: .expr, then: .block, arms: .many(elseIf), last: .opt(elseEnd)) -> expr {
    builtin.node.if(c, then, arms, last)
}
```

The compile-time forms (syntax.dk) are the same with `"#", .glued, if` for `if` and `else #if`: `#if` as an expression, and `using #if` as a
statement and as an item, whose branches are `.itemBlock`s. The last `else { }` is the same pattern as the run-time one.

### Errors

```text
if n { }                       // expected bool, found i32 (write n != 0)
if c { 5 }                     // `if` without `else` is `()`, the block is i32
if c { 1 } else { "a" }        // the branches differ: i32 and string
if o is .some(v) { } else { use(v) }          // `v` is bound only when the test is true
if o !is .some(v) { use(v) }                  // `v` is bound only in the `else` branch
#if debug { helper :: fn() { } }              // `helper` is declared in a scoped `#if`; write `using #if`
```

## 32. Ranges

Six forms, all operators declared in `ops.dk`, none with a special case in the grammar.

```text
a..b     a..=b     a..     ..b     ..=b     ..
```

| Written | Value (library type) | Meaning |
|---|---|---|
| `a..b` | `Range` | `a` up to but not including `b` |
| `a..=b` | `RangeInclusive` | `a` up to and including `b` |
| `a..` | `RangeFrom` | `a` to the end |
| `..b` | `RangeTo` | the start up to but not including `b` |
| `..=b` | `RangeToInclusive` | the start up to and including `b` |
| `..` | `RangeFull` | everything |

- `..` and `..=` are binary operators, below arithmetic and above comparison, and not associative (`a..b..c` is an error). `0..n+1` is
  `0..(n+1)`. Whitespace around them is free. A range is a value: `r := 0..10`. The bounds have the same ordered type (an integer, a
  `char`). `5..5` and a start above the end are empty, and a start above the end is an error only when the range is used as a slice bound.
- Lexing: `.` and `=` are operator characters, `:` and `#` are not (`common/src/lexer/char_utils.rs`), so `..=` is one token. `1..` is the
  integer `1` and `..`: a number followed by `.` is an integer only when a name or digit follows it (a lexer test pins this down).
- There is no other range syntax. Steps, reversal and the length form are iterator methods, as in Rust: `(0..10).step(2)`, `(0..10).rev()`,
  `(a..).take(n)`. A method binds tighter than `..`, so the range is parenthesized, `(..).rev()`. Considered and left out: `a..b:s` and
  `step`/`by` as syntax, `a..#n`, `^n` for the end, `...` for the remaining dimensions, negative indexes.
- Uses: `for i in 0..10`, indexing (`xs[1..4]`, `t[.., 0..4]`), patterns (`x is 1..=9`, in `match`), and a restricted integer type's bounds
  (`u32 within 0..=100`, section 24), where a start above the end wraps instead of being empty.

## 33. Arrays, dictionaries and tensors

All of it is library structs and functions (literals go through hooks, section 30 item 5). The compiler knows none of these types except the
storage of a fixed array (section 26).

### Types

```text
FixedArray(T, N)      fixed array (N a comptime value)       FixedArray(i32, 3)
Slice(T)              slice: a borrowed view                  (section 26)
Vec(T)              growable array: owns heap memory
Tensor(T, [2, 3])     tensor of those dimensions (`[2, 3]T`)   Tensor(i32, [10, 10, 10, 10])
Tensor(T, [-1, 4])    dynamic leading dimension (`[?, 4]T`)    Tensor(f32, [DYN, 4])
TensorView(T, Dims)   non-owning N-D `memref.view`             TensorView(f32, [2, 3])
Map(K, V)             dictionary                               Map(str, i32)
Tensor :: struct($T: type, $Dims: []isize) { ... }
```

- Array and tensor are separate types. `Tensor($T, $Dims)` (`std.tensor`, re-exported in `std.prelude`) is an **owning** heap tensor
  allocated through `context.allocator` (RAII `@drop`), backed directly by DIL's native N-D `builtin.memref.make(T, Dims)` (`memref<...xT>`).
  `TensorView($T, $Dims)` (`std.core.tensor`, re-exported in `std.core.prelude`) is a non-owning `@repr(transparent)` view (`memref.view`, `~Send`).
- **Dynamic dimensions & type sugar**: `Dims` is `[]isize` where `>= 0` is a static extent and `-1` (`DYN`) is a dynamic `?` dimension.
  Multi-dimensional comma syntax `[d0, d1, ...]T` (and `[?]T`) desugars directly to `Tensor(T, [d0, d1, ...])` with `?` mapping to `-1`:
  - `[4]T` → `FixedArray(T, 4)` (unchanged)
  - `[]T` → `Slice(T)` (unchanged)
  - `[2, 3]f32` → `Tensor(f32, [2, 3])` (`memref<2x3xf32>`)
  - `[?, 4]f32` → `Tensor(f32, [-1, 4])` (`memref<?x4xf32>`)
  - `[?, ?, ?]f32` → `Tensor(f32, [-1, -1, -1])` (`memref<?x?x?xf32>`)
  - `[?]i32` → `Tensor(i32, [-1])` (`memref<?xi32>`)
- **Dynamic-only constructors**: `zeros`, `filled`, and `fromSlice` take **only** the dynamic (`?` / `-1`) dimension extents via
  `...[dynCount(Dims)] dynDims: usize` — static dimensions are never repeated:
  - `([2, 3]f32).zeros()`, `([2, 3]f32).filled(1.0)`, `([2, 3]f32).fromSlice(s)` (0 dim args)
  - `([?, 4]f32).filled(1.0, rows)` (1 dim arg)
  - `([?, ?, ?]f32).zeros(d, h, w)` (3 dim args)
- Both `Tensor` and `TensorView` implement `Shaped` and `Index` (`Rank :: Dims.len()`), unlocking `t[i, j]`, `for v in t`, `for inout v in t`,
  `for c in t.indices()`, and seamless 1D/2D/3D GPU offload inside `gpu.run { ... }`.
- `FixedArray(FixedArray(T, 4), 3)` is an array of arrays, a different type from `Tensor(T, [3, 4])` (the same row-major storage, explicit
  conversions).

### Literals

```text
a := [1, 2, 3]                    // FixedArray(i32, 3) by default
t: Tensor(f32, [2, 3]) = [[1, 2, 3], [4, 5, 6]]   // a nested list: the expected type decides
z: Tensor(f32, [4, 4]) = [0; _]             // repeat, the dimensions taken from the type
o := [1.0; 3, 3]                  // no annotation: the dimensions are given
m := ["a": 1, "b": 2]             // entries with `key: value`; `[:]` is the empty map
```

- A list literal is one form, `"[", entries, "]"`, where an entry is an expression with an optional `: expression`. The compiler needs all
  entries to have a colon or none. The expected type picks the container, and the elements go to a hook of that type (`fromElements`,
  `fromPairs`; section 30 item 5). Every container, the library's and the user's, gets literals through the same hook.
- Repeat is `[value; dims]`, where each dimension is an expression or `_`, which takes it from the expected type. `_` with no expected type is
  an error that says so, and a dynamic dimension can't be inferred (write the size).
- `[]` with no expected type is an error (the element type is unknown).

### Dictionaries

- The type is the library's `Map(K, V)`. Its literal is the list literal above, so `m: Map(str, i32) = ["a": 1]` and
  `e: Map(str, i32) = [:]`. Without an annotation the key and value types come from unifying the entries. A duplicate constant key in a
  literal is a compile-time error.
- `Map` iterates in insertion order, so a result never depends on the run (builds are cached and the compiler runs maps at compile time).
  `HashMap` is the unordered one with no promise about order, and `SortedMap` iterates by key. A key type must be hashable and equal-comparable,
  stated as a `where` on the type (section 35).
- Open: reading a missing key (`m[k]` stopping or giving `Option(V)`) and the default hasher, to be settled after the syntax (section 30 item 27).

### Indexing

- One postfix form, a comma list of expressions: `a[i]`, `t[i, j]`, `t[.., 0..4]`. It is the subscript operator `[]` (section 22): the
  overloads of `[]` for the receiver's type decide what each entry means, found as other operators' are (the module's functions, the
  receiver type's extensions and its module). A type gets indexing by overloading it, usually in its `extend`:
  ```text
  extend Grid {
      [] :: fn.op.subscript(self, x: usize, y: usize) -> u8 { ... }
  }
  g[1, 2]
  ```
  The compiler indexes only the storage (`builtin.array.make`, `self.raw[i]` inside `FixedArray`'s overload) and, in `unsafe`, a pointer. An integer drops that dimension and a range keeps it; missing trailing dimensions are `..`. A slice is a view (a borrow of
  the receiver), and `.copy()` makes an owned value. Out of range stops the program.
- A trailing comma is allowed and means nothing. An empty slot (`t[, 0..4]`) is an error: write `..`.

```text
img: Tensor(u8, [480, 640, 3]) = load(path)
img[100..200, 50..150, 0]          // a Tensor(u8, [100, 100]) crop of the red channel
img[(..).rev(), .., ..]            // flipped vertically
n := readCount()
buf: Tensor(f32, [?, 3]) = [0; n, 3]         // the first dimension chosen at run time
```

*Not built yet:* the repeat literal `[value; dims]`. There is no `Array(T)`: the growable array is `Vec(T)`.

## 34. Variadics

One marker, `...`, in a parameter list, and a spread (`...expr`) in a call or subscript argument list.

```text
sum      :: fn(...xs: i64) -> i64 { total: i64 = 0; for x in xs { total = total + x }; return total }  // `xs` is `Slice(i64)`
dot3     :: fn(...[3] v: i64) -> i64 = v[0] + v[1] + v[2]                                               // `v` is `FixedArray(i64, 3)`
sumFixed :: fn(...[$N] xs: i64) -> i64 { total: i64 = 0; for i in 0..N { total = total + xs[i] }; return total }  // `xs` is `FixedArray(i64, N)`
sumWild  :: fn(...[_] xs: i64) -> i64 { total: i64 = 0; for i in 0..xs.len() { total = total + xs[i] }; return total }  // anonymous `FixedArray(i64, N)`
[]       :: fn.op.subscript(item: in some Index, ...[item.Type.Rank] i: usize) -> in item.Type.Elem = item.index(...i)         // read
[]       :: fn.op.subscript(item: inout some Index(_), ...[item.Type.Rank] i: usize) -> inout item.Type.Elem = item.index(...i) // write
```

Four homogeneous variadic spellings are supported (no brackets = `Slice`, brackets = `FixedArray`), and inside the body the parameter is a plain slice or fixed array with nothing special about it:

- **Dynamic slice variadic — `...xs: T`**: inside the function, `xs` has type `Slice(T)`. At the call site, zero or more positional
  arguments of type `T` are packed into a temporary stack array and passed as a `Slice(T)` (zero arguments pass an empty slice).
  A concrete `...xs: T` compiles once regardless of call arity. `T` may also be generic (`...xs: $T`) or trait-bounded (`...xs: some Integer`),
  instantiated per element type.
- **Fixed-arity variadic — `...[N] xs: T`**: inside the function, `xs` has type `FixedArray(T, N)` (desugared `[N]T`), so normal array
  assignment (`a: FixedArray(T, N) = xs`), indexing (`xs[i]`), and forwarding (`call(...xs)`) work directly. `N` is a compile-time `usize`
  expression: a literal (`...[3]`), a constant (`...[RANK]`), an associated constant (`...[Self.Rank]`), or a dependent expression over an
  earlier parameter (`...[item.Type.Rank]`). Call sites must supply exactly `N` arguments (after expanding any fixed-size spreads).
- **Inferred fixed-arity variadic — `...[$N] xs: T` and `...[_] xs: T`**: infers `N: usize` at each call site and monomorphizes the function
  per count `N`, giving `xs` the type `FixedArray(T, N)`. With `$N`, `N` is bound as a compile-time `usize` usable in `where` clauses
  (`where N > 0`), return types (`-> FixedArray(T, N)`), and loops (`for i in 0..N` lowers to a constant-bound `affine.for`). With `_`, the
  count is anonymous — useful when you want per-arity `FixedArray` specialization (`xs.len()`, fixed-arity forwarding `other(...xs)`) without
  naming `N`.
- **Spreads (`...expr`) in calls and subscripts**:
  - `f(...arr)` spreads a `FixedArray(T, K)` (or array literal `...[1, 2, 3]`) into any variadic parameter (`...xs: T`, `...[N] xs: T`,
    `...[$N] xs: T`, or `...[_] xs: T`) **or** positionally into ordinary non-variadic parameters (`add2(...pair)`, `combine(1, ...pair, c = 9)`),
    and may be freely mixed with scalar arguments and other fixed-size spreads (`f(a, ...pair, b)`).
    Passing a single `FixedArray(T, N)` directly to a `...[N]`, `...[$N]`, or `...[_]` parameter forwards the array value without copying
    elements one by one.
  - `f(...slice)` forwards a `Slice(T)` directly to a dynamic `...xs: T` parameter (without copying). A dynamic `Slice(T)` cannot be spread
    into a fixed-arity (`...[N]` / `...[$N]` / `...[_]`) parameter or a non-variadic function because its length is not known at compile
    time, and cannot be mixed with extra positional arguments in the same variadic pack.
  - Subscript calls support spreads identically: `grid[1, 2]`, `grid[...coords]`, `grid[1, ...tail]`.
- **Trait conformance symmetry & associated inference**: when a trait requirement has a fixed-arity variadic whose count resolves to a known
  constant `N` (such as `index :: fn(mode self, ...[Self.Rank] i: usize) -> mode Self.Elem`), `...[N] xs: T` matches `N` scalar parameters
  `(x0: T, ..., xN-1: T)` symmetrically. Furthermore, omitted associated types (`Self.Elem`, `Option(Self.Item)`) and associated constants
  (`Self.Rank` in `...[Self.Rank]`) are inferred automatically from the extension's witness methods whenever uniquely determined (explicit
  declarations always take precedence, and conflicts across methods are reported):
  ```text
  extend Slice($T): Index { index :: fn($m self, i: usize) -> m T where m != .move = ... }            // infers Rank :: 1, Elem :: T
  extend Mat2: Index      { index :: fn($m self, r: usize, c: usize) -> m i64 where m != .move = ... } // infers Rank :: 2, Elem :: i64
  ```
  Generic callers (`item.index(...i)`) unpack `FixedArray(usize, Rank)` directly into those scalar parameters.
- **Parameters after the variadic one** are given by name (section 21's rule), so a variadic parameter need not be last. The variadic one takes
  every positional argument left over, and what follows it is named or takes its default:
  ```text
  scaled :: fn(factor: i64, ...xs: i64, bias: i64 = 0) -> i64
  scaled(2, 3, 4)                  // factor = 2, xs = [3, 4], bias = 0
  scaled(2, 3, 4, bias = 5)        // factor = 2, xs = [3, 4], bias = 5
  ```
  A positional argument can never reach a parameter after the variadic one, and the variadic parameter itself can't be named or have a default value.
- **Rules**: a function may declare at most one variadic parameter, and a variadic parameter cannot have a default value.
- **Heterogeneous packs *(Proposed)*:** `...args: Any` (a `Slice(Any)` of borrowed views) and static heterogeneous tuple packs
  `...args: $Ts` with `#for` unrolling and `Tuple(...Ts)` are reserved for future work.

## 35. Constraints and specialization

`where` after the result type holds comptime conditions over the binders (section 19). It takes one of three forms:

```text
transpose :: fn(t: Tensor($T, $S)) -> Tensor(T, S.reversed()) where S.len() == 2 { ... }       // an expression
transpose :: fn(t: Tensor($T, $S)) -> Tensor(T, S.reversed()) where S.len() == 2, Numeric(T) { ... }   // a list: all must hold
reshape :: fn(t: Tensor($T, $A), $B: Slice(isize)) -> Tensor(T, B)
where {
    n := product(A)
    require(n == product(B), "cannot reshape {A} ({n} elements) to {B}")
} { ... }                                                                                        // a block
Tensor :: struct($T: type, $Dims: Slice(isize)) where { ... } { ... }                                   // on a type too
```

*Not built yet:* only the single-expression form. Join conditions with `&&` (`where Copy(T) && Eq(T)`), as the standard library does; the comma list and the
`where { ... }` block do not work.

- **A choice.** In a `where`, `x == a | b | c` holds when `x` is one of them, and `x != a | b` when it is none: types
  (`T == str | char`), literals (`mode == "read" | "write"`), variants (`d == .up | .down`) and constants (`n == READ | WRITE`).
  No union type is made. In brackets `(a | b)` is the operator, so `flags == (READ | WRITE)` compares with the bits of both.
  Elsewhere `|` is the operator as usual.
- **A parameter of several types.** `v: str | char` is `v: $T where T == str | char`: the function is made once for each type the
  calls give, and `#if v.Type == str` tells them apart. A literal takes the first named type it fits (`5` is `i64` for `i64 | bool`).
  It is not a union type: `str | char` cannot be written anywhere else, and the body knows of `v` only what it knows of a `$T`:
  what a type has is used inside an `#if v.Type == ...` branch. A body is not a `where`, so a test there names one type
  (`v.Type == str`), not a choice.
  **Literals and variants** may be among them (`x: i32 | .wrap | "all"`). A value of a listed type is passed as usual (so `3` is an
  `i32` there); any other literal or variant must be written at the call, and the function is made once for it. `#if x == .wrap`,
  `#if x == "all"` and `!=` tell which was given. A variant has no run-time value, so it can only be compared.
- A `where` block runs at compile time with the binders and comptime values only. It succeeds if it reaches the end (or its last expression is
  `true`). A list is a block of conditions that names the one that failed. In `where S.len() == 2 { body }` the `{` after the clause is the
  body: as for an `if` condition, a clause does not take a trailing closure (while `T.{ ... }` struct literals are unambiguous).
- Specialization is an overload set whose candidates differ in `where`: filter by the signature, then by `where`, and take the one left.
  If none is left the error lists every candidate with the condition that failed and its value:
  ``rejected: `sizeOf(T) == 4` is false: `sizeOf(T)` is 8``. Of `A && B` it names the first part that failed, of `A || B` both.
  A method that an extension's `where` withholds is reported with that clause, and a generic argument a type's `where` refuses
  is `E360`. An argument that may be only a few types is told which (``takes `str` or `char`: write `"3"` or `'3'` ``).
- **Which of two that fit is called** follows C++'s ordering. *Patterns first:* a candidate whose parameter types cover another's loses
  (`$T` covers `Wrap($U)`, which covers `Wrap(i64)`; `($A, $B)` covers `($T, T)`). *Then conditions:* with equal patterns, one whose
  `where` and bounds are all of the other's and more wins; a named predicate is opened to its body, so `Unsigned(T)` includes
  `Integer(T)`. Candidates neither rule orders are an ambiguity at the call. One exception: a blanket over a trait's types
  (`extend $A where Allocator(A)`) adds overloads, so one that gives another type is left to the type expected.
- `require(cond, msg)` inside a `where` block rejects the candidate with `msg` (a soft failure, not a compile error). Its details are
  open (section 30 item 29).


## 36. Vectors (`Simd`)

A SIMD vector is a primitive vector type over the IR's `vector<NxT>` (fixed) and `vector<[N]xT>` (scalable: `N` times the hardware's `vscale`, SVE/SME/RVV), constructed via `core.simd.Simd` and `SimdLanes`:

```text
SimdLanes :: enum {
    auto,           // scalable 128-bit base (16×u8, 8×u16, 4×f32, 2×f64, scaled by vscale)
    scalable(u30),  // scalable vector with at least N lanes (N * vscale at runtime)
    fixed(u30),     // exact fixed lane count (Sized)
}

Simd :: fn($Elem: type, $lanes: SimdLanes = .auto) -> type

v: Simd(f32)                    // vector<[4]xf32>: default scalable (lowered early to fixed on NEON/AVX2/AVX-512)
w: Simd(f32, .fixed(8))         // vector<8xf32> (exact fixed width, Sized)
s: Simd(u16, .scalable(16))     // vector<[16]xi16>: explicit scalable base (e.g. widening Simd(u8))
f32x4                           // shorthand for Simd(f32, .fixed(4)); u8x16, i32x4, boolx16, ...
```

- **Default is scalable (`Simd(T)` = `Simd(T, .auto)`)**: on ARM SVE/SVE2 and RISC-V RVV it compiles natively to `<vscale x N x T>`; on fixed-SIMD targets (NEON, SSE2, AVX2, AVX-512, Wasm SIMD128) DIL's early `lower-scalable-vectors` pass specializes `vector<[N]xT>` and `vector.vscale` to native fixed width (`16`/`32`/`64` bytes) before optimization passes run.
- **`V.lanes()` and `V.byteSize()`** work uniformly on both fixed and scalable vectors (`V.LANES` is fixed-only; `simdLanes(V) -> SimdLanes` preserves fixed/scalable shape across `Simd(U, simdLanes(V))`). A fixed vector with `1` lane is the scalar type, never `vector<1xT>`; a scalable `.scalable(1)` is a real vector (`vector<[1]xT>`).
- **Unified predicate-first `Mask` (`V.Mask` / `SimdMask(V)`)**: lane-wise comparisons (`.==`, `.!=`, `.<`, `.<=`, `.>`, `.>=`) return `V.Mask` preserving fixed vs scalable. `any`, `all`, `none`, `countOnes`, `firstSet`, `lastSet`, `clearFirstSet`, `prefix`, and `select` work on both fixed and scalable masks with no 64-lane cap (`toBitmask() -> u64` / `fromBitmask(u64)` are fixed-only for `<= 64` lanes).
- `V.splat(x)` and `V.iota()` (`llvm.intr.stepvector`) work on both fixed and scalable vectors; `fromArray` / `toArray` and fixed-lane `split`/`concat`/`rotate*`/`shift*` are fixed-only (`FixedSimd`).

### Scalable vectors have no compile-time memory size

- A scalable vector's byte size is only known at run time (`V.byteSize()`), so it is `!Sized` for memory layouts: `[N]Simd(T)`, `Slice(Simd(T))`, `Vec(Simd(T))`, `@repr(c)` / `@repr(packed)` structs, unions, C FFI, and compile-time `sizeOf(Simd(T))` / `alignOf(Simd(T))` are rejected at compile time (use `Simd(T, .fixed(N))` or `f32x4`/`u8x16` instead).
- **Register-only aggregates are allowed**: plain structs holding `Simd(T)`, tuples `(Simd(T), Simd(T))`, and single-data enums like `Option(Simd(T))` are valid as SSA values, locals, parameters, and return values (lowered to fixed structs on fixed targets, or dissolved into leaf registers by `flatten-scalable-aggregates` on SVE/RVV).
- The VM runs scalable vectors at `vscale()` (`DARK_VSCALE` overrides it for testing `vscale = 1, 2, 4, ...`). On Apple Silicon hosts with SME (`vscale() > 1`), the JIT marks functions containing scalable vectors with `aarch64_pstate_sm_body`.
- A two-dimensional scalable vector (an SME tile, `vector<[4]x[4]xf32>`) is a separate library type, `Tile($T, $Rows, $Cols)`, with its own operations (outer product, tile loads). *(Proposed.)*

## 37. Pattern matching: `match` and `#match`

`match` is an expression with patterns, as in Rust and Swift. There is no `switch` and no fall-through. It is written with `fn.syntax`
(section 9), and its patterns are the same `.pat` the `is` operator and declarations use.

```text
match value {
    .some(v) if v > 9  => "big",
    .some(v)           => "small",
    .none              => "none",
}
```

- An arm is `pattern [if guard] => expression-or-block`, and arms are separated by commas. After an arm that ends in `}`, or when the next arm starts on a new line, the comma is
  optional (the same inference as the `;` after a block-like statement). A trailing comma is allowed.
- The value of the `match` is the value of the chosen arm, so all arms have one type. A `never` arm (`return`, `break`) is ignored in the join, and
  the expected-type rule for `Option(T)` of section 31 applies. A scrutinee that is a place is matched by reference (section 4). `match x {` follows the
  `if` condition rule: `x` does not take a trailing closure (while `T.{ ... }` struct literals are unambiguous).
- Patterns are described below (the grammar, `as`, predicates, constants, slices, modes). Exhaustiveness and unreachable arms are in
  "Exhaustiveness". A value not covered is a compile-time error that names it; an arm that can never match is a warning.
- The catch-all is `_`. It needs no marker even on an enum: tools show what it covers (see "Diagnostics and tools"), and a project may turn a lint on.

```text
area :: fn(s: in Shape) -> f32 {
    return match s {
        .circle(r)  => 3.14159 * r * r,
        .rect(w, h) => w * h,
        .point      => 0,
    }
}
```

### Patterns

```text
pat  := alt [as name]                   // `as` is the loosest pattern operator
alt  := [|] prim { | prim }             // a leading `|` lets a long or-pattern sit one alternative per line
prim := _                               // anything, binds nothing
      | name                            // a binder: always a new name (below)
      | literal | lo..hi | lo..=hi | lo.. | ..hi | ..=hi
      | .variant(pat, ...)  | T.variant(pat, ...)
      | T.{ field = pat, field, .. }  | .{ field = pat, field }       // a struct; a field left out is `_`
      | (pat, ...)  | (name = pat, ...)                              // a tuple, positional or named (all or none, E252)
      | [pat, ..rest, pat]                                             // a slice or fixed array
      | T                                                              // a type: a union member or a `dyn` value
      | section                                                        // a predicate: `_ > 0`, `isDigit(_)`
      | section is pat                                                 // a view: `parseInt(_) is .ok(n)`
```

- **One rule for `as`: the left side is what must match, the right side is the name you get.** `IoError as e` (a type pattern, as before),
  `1..=9 as n`, `(.a | .b) as k`, `.some(.{ port = 1..=1023 }) as p`. Rust's `n @ 1..=9` is not used: it puts the name first and the
  test after it. `as` binds looser than `|`, so `.a | .b as k` names the whole or-pattern.
- **A struct pattern may leave fields out without `..`.** Adding a field to a struct can't change what an existing pattern means, so
  there is nothing to protect; `..` may still be written for the reader. Tools show the fields a pattern leaves out.
- **Or-patterns** bind the same names with the same types and the same mode in every alternative (E-code as for `is`). An alternative that an
  earlier one already covers is a warning.
- **Destructuring parameters.** An irrefutable pattern may stand where a parameter name does: `dist :: fn(.{ x, y }: Point) -> f32`.
  It is the rule `for` already follows (section 38); a refutable pattern there is an error that names it.

### Constants are never bare

A bare identifier in a pattern is **always a binder**. It never means "compare with the constant of that name", which is how Rust turns a
typo or a missing import into a catch-all.

```text
MAX :: 10
match n {
    _ == MAX => "limit",        // the constant: a predicate
    _ > MAX  => "over",
    x        => "under {x}",    // a new name
}
```

- A binder with the same name as a constant or a variant in scope is an error that says to write `_ == NAME` (or to rename the binder).
  Variants are written with their dot (`.none`), so they have no such problem.
- A mistyped name still binds, but it matches everything, so the arms below it are reported as unreachable (see "Exhaustiveness").

### Predicate patterns (sections)

The partial application of section 21 is a pattern. A *section* is an expression with one hole `_` that is a whole operand or argument
(`_ > 0`, `_ == MAX`, `isDigit(_)`, `clamp(_, 0, 255) == 7`), and it matches when applying it to the value gives `true`.

```text
match (a, b) {
    (.some(_ > 0), .some(_ > 0)) => "both positive",
    (.none, _ == other)          => "none and other",
    (.some(isDigit(_)), _)       => "a digit",
    _                            => "other",
}
```

- **One level, as everywhere sections are used** (section 21): `_ % 2 == 0` is an error that says to use a guard. This keeps patterns readable.
- A predicate nests at any depth and needs no name; a guard (`if`) sits outside the pattern and needs a binder. A guard still serves what a
  section can't say. A predicate and a name combine with `as`: `(_ > 0) as n`.
- **Evaluation.** A predicate runs in arm order, left to right, at most once per arm per match, and is skipped when an earlier part of its arm
  fails. It must be free of effects in the sense of section 43 (function facts); a function with an effect is an error here.

#### `f(_) is pat`: views and extractors, with no new declaration

To match what a function makes of the value, apply the function to the hole and match its result with `is`:

```text
match tok {
    "+" | "-"                              => .op(tok),
    parseInt(_) is .ok(n)                  => .push(n),
    stripPrefix(_, "cmd:") is .some(rest)  => run(rest),
    _                                      => .error,
}
```

- `section` alone is `section is true`. Any function works: there is no `@pattern` attribute, no extractor declaration and no argument-order
  rule (the other arguments are the call's own).
- **Sharing.** When the function is pure (section 43) its result for the scrutinee is computed once and shared by the arms that apply the same
  function to the same arguments, and those arms are checked against the result's type as one column. A function that is not known pure is
  called per arm and is opaque to exhaustiveness, like a guard.
- A *total* view is therefore exhaustive without a marker: `polar(_) is (r, _) if r < 1.0` followed by `polar(_) is (_, a)` covers every
  `(f64, f64)`, because the arms are patterns over one shared result.

### Slices, arrays and strings

```text
match xs {                         // xs: Slice(T)
    []                 => "empty",
    [x]                => "one {x}",
    [first, ..rest]    => "first {first}, then {rest.len} more",   // `rest` is a Slice(T), a view of the scrutinee
}
match pair { [a, b] => a + b }     // a FixedArray(T, 2): its length is known, so one arm is exhaustive
match xs { [.., last] => last, [] => 0 }
match xs { [a, .., b] => a + b, _ => 0 }
```

- Elements are patterns, and one `..` or `..name` takes the rest. A fixed array of the wrong length is a type error; a slice is checked by
  length class (`0`, `1`, ..., `n` or more), so `[]` with `[first, ..rest]` is exhaustive.
- **`..x` inside `[ ]` is always the rest binder.** A prefix range there is parenthesized (`(..HI)`); constants are not bare in a pattern anyway.
- `rest` is a projection of the scrutinee (section 26), so its mode follows "Binding modes". A growable `Vec(T)` or `String` is matched through
  its view: `match xs[..] { ... }`.
- **Strings.** A literal pattern on a `str` (or a `String`'s view) compares the bytes; `"GET" | "POST" => ...` is an or-pattern of literals. A string is
  never exhaustive without a catch-all. A prefix or suffix is a view: `stripPrefix(_, "cmd:") is .some(rest)`.

### Binding modes

The mode is set **once, by the scrutinee**; a binder may only ask for the same or a stricter one. There is no `ref`, no `ref mut` and no `&` pattern,
and the mode never changes inside a nested pattern.

| scrutinee | bindings are |
|---|---|
| a place (a variable, a field, an `in` parameter) | read-only views of its parts; a view ends with its arm |
| `match inout x`, or `inout v` on one binder | mutable views; needs a mutable place |
| `match move x`, or `move v` on one binder | the part, moved out; needs an owned place. After an arm that moved, `x` is partly moved on the paths through that arm |
| a value (a call result, a temporary) | owned by the match: each binder takes its part (a copy for a copy type) |
| a tuple literal `(a, b)` | a tuple *of places*: nothing is built, and each element keeps its own mode, so `match (self, other)` borrows both |

- A binder in a place-match is a projection of the scrutinee (section 26): writing through an `inout` binder writes the original.
- A **guard** sees every binding as a read-only view, even a `move` one; the move happens after the guard passes.
- A `move` binder under an or-pattern moves in every alternative.

### Exhaustiveness

Exhaustiveness and unreachable arms are one algorithm, Maranget's usefulness over a matrix of the arms' patterns: an arm is *useful* if some
value reaches it that no unguarded arm above it matches, and the `match` is exhaustive if a catch-all row would be useful (no arm is). The constructors
it splits on are the variants of an enum, `true` and `false`, a tuple's or struct's fields, an integer's interval segments (below), and a slice's
length classes.

- **An arm no value can reach is a warning**, not an error (it is often a half-finished edit). It carries a second label on the arm or arms
  that cover it, and the same warning applies to an alternative of an or-pattern. A mistyped name that became a binder shows up here: every arm
  below it is unreachable. A pattern the checker can't model is never reported: a doubtful arm is not called dead.
- A guarded arm never counts towards covering later arms (its guard may fail), but it is itself checked for being reachable.
- **Opaque patterns** (a guard, a predicate with a non-constant operand, `f(_) is pat` for a function not known pure) never cover anything, so
  a `match` that relies on one needs a catch-all.

#### Interval sets

A predicate whose operand is a compile-time constant on an ordered scalar (an integer, a `char`, a `bool`) is exact: it is turned into a set of
intervals, the same representation a range pattern has.

```text
_ >= 0   ->  [0, max]          _ < 0   ->  [min, -1]          _ == 5   ->  [5, 5]
_ != 5   ->  [min, 4] u [6, max]                               1..=9    ->  [1, 9]
```

For each column the checker collects every arm's interval boundaries, splits the type's domain into the segments they make, and uses each segment
as a constructor: a sort per column, O(k log k) for k arms. Results:

- `_ < 0 | _ >= 0` is exhaustive on an integer type, and `0..=255` on a `u8` needs no `_` (as does `0..=99` on `u8 within 0..=99`).
- A missing case is named as a range, `` `i32.min..=-1` ``, not just "not exhaustive"; an arm inside an earlier arm's interval is unreachable.
- **Floats are never exhaustive from comparisons**: `_ >= 0.0` and `_ < 0.0` both miss NaN, so a catch-all is required. (A pattern that
  claimed otherwise would be unsound.) A float literal or range may still appear in an arm.
- **It is not a general solver.** No SMT, no search, no timeouts. The rule is one sentence: comparisons with constants on ordered scalars are tracked
  exactly, everything else needs a catch-all. A predicate with a run-time bound (`_ < n`) is opaque. (Later: two arms that compare against the
  same pure local value, `_ < n` and `_ >= n`, may share it as one symbolic boundary.)

### Remainder typing

After the unguarded arms above it, a binder (or `_`) at a position whose type is a union has the type of **what is left**. With the error unions of
section 42 that handles some errors and forwards the rest with no conversion:

```text
handle :: fn(r: Result(Config, IoError | ParseError)) -> Result(Config, ParseError) {
    return match r {
        .ok(c)             => .ok(c),
        .err(IoError as e) => .ok(Config.fallback(e)),   // handled here
        .err(rest)         => .err(rest),                // rest: ParseError
    }
}
```

- When one member remains, the binder has that member's type; when none remains the arm is unreachable (a warning), and the `match` needs no catch-all.
- It applies at any depth where the position's type is a union, and it needs no syntax. Only unions now: a "variants of `E` except `.a`" type for
  enums is not part of this design.

### Narrowing into refinement types

A pattern that restricts an integer gives its binder a restricted type (section 24): `1..=9 as n` binds `n: u8 within 1..=9`, and so does a
predicate with a constant (`(_ >= 0) as n`). The restriction is a fact the optimizer uses, so an index in range by construction needs no bounds check
(as in section 38):

```text
match i { 0..=7 as k => table[k], _ => 0 }      // `k: usize within 0..=7`; the check on table[k] folds away
```

### Diagnostics and tools

- Existing: E284 (the `match` leaves out ...) names the uncovered values; with interval sets it names ranges. New (codes assigned when built):
  the unreachable-arm warning with its covering label, the redundant-alternative warning, a binder named like a constant or a variant, a
  predicate with an effect, a refutable pattern where an irrefutable one is needed.
- Language server: a `_` arm shows what it covers as an inlay hint (`_  // .none`), with the same list on hover; a code action expands `_` into
  the arms it stands for; another adds the missing arms of an exhaustiveness error; a struct pattern shows the fields it leaves out; an
  unreachable arm is greyed. An opt-in lint (off by default) forbids `_` over an enum for a project that wants it.

### Not in this design

- **Rejected:** `@pattern` extractor declarations (a section and `is` do the job, above); `ref`, `ref mut` and `&` patterns; `n @ pat`; an `else`
  arm in place of `_`; multi-clause functions that dispatch by pattern (they collide with the overload rules); modular or SMT reasoning for
  exhaustiveness; postfix `.match { }` (a second way to write one thing).
- **A declaration with `else`:** `.rect(w, h) := shape else { return }`. The names are bound by the statements after it;
  the value and the block see what was in scope before (`.some(cfg) := cfg else { return }`). The block must leave. The
  pattern starts with `.`, as a variant of the value's type; `??` is not used here, as it unwraps the value before a
  pattern could see it. Also deferred: bit patterns for
  integers (`0b10xx_0001`, `x` is don't-care: it tests `value & mask == bits`, and exhaustiveness splits by mask, for decoders and the VM's
  instruction set); remainder types for enum variants; symbolic boundaries; `@nonexhaustive` on a library enum (no `_` needed inside its package,
  required from another); `@cold` and `@likely` on an arm.

### Build order

1. A warning path in the checker, and unreachable arms (usefulness over the existing matrix).
2. Interval sets: range patterns, constant predicates, `char`, with the float rule.
3. `as` sub-binding, a leading `|`, the binder-versus-constant error.
4. The tuple-of-places scrutinee and the binding-mode rules.
5. Slice, array and string patterns.
6. Remainder typing for unions.
7. Refinement narrowing.
8. `section is pat`, with purity sharing (needs the function facts of section 43).
9. Destructuring parameters; the language-server actions and hints.

### Compile-time `#match`

`#match` is to `match` what `#if` is to `if` (section 31): the scrutinee is a compile-time value, only the chosen arm is checked and compiled, and
the arms may have different types, so the result (a value or a type) depends on the scrutinee. A plain `match` can't do that, because its arms must
agree and are all checked. That is why the keyword is written.

```text
describe :: fn($T: type) -> String {
    return #match T {
        i32        => "32 bits",              // types are compared; only the chosen arm is checked
        f32        => "float",
        _          => "other",
    }
}

Wide :: fn($T: type) -> type { return #match T { i32 => i64, f32 => f64, _ => T } }
```

- The scrutinee must be comptime-known: a `::` constant, a binder, `T.Info`, or an expression of those. A run-time variable is an error, even
  if the optimizer could fold it. The patterns are checked for exhaustiveness in every arm, but only the chosen arm's body is checked and compiled;
  an unchosen arm must parse and its names are not resolved. The type of the `#match` is the type of the chosen arm.
- A guard in a `#match` must be comptime too (`.int(i) if i.bits > 32`).
- It is a form, `fn.syntax(#, .glued, match, s: .expr, "{", arms: .many(Arm, ","), "}") -> expr`, sharing the arm patterns with `match`.
- Tools mark the arms that were not chosen (greyed, "not selected at compile time").

*Not built yet:* predicate patterns (`_ > 3`, `_ == MAX`), view patterns (`f(_) is p`), array and slice patterns (`[first, .., last]`) and `match inout x`. Use a
guard (`x if x > 3`) where one fits.

## 38. Loops

```text
for x in xs { }                              // anything that iterates
for (k, v) in map { }                        // the binder is a pattern (irrefutable)
for i in 0..n { }                            // a range is an iterator; `.rev()`, `.step(2)` are methods
for i in 0..n, j in 0..m { }                 // a product: one `in` per variable, `j` fastest
for (x, y) in (xs, ys) { }                   // a zip: a tuple of iterables, iterated in step
for (x, i) in (xs, 0..) { }                  // the index is a zipped open range: no `enumerate`
while i < n { }
while it.next() is .some(x) { }              // a pattern condition, with the `is` binding rules
for { }                                      // until a `break`
#for a in args { }                           // compile time: unrolled over a tuple, a pack or a comptime array
for.parallel i in 0..n, j in 0..m { }        // independent iterations
```

- **One `for` over anything that iterates.** There is no C-style `for`: a range counts, and `(a..b).step(s)` strides. A comma at the top level of
  the header is a product of clauses, each `pattern in iterable` (a later range may use an earlier variable: `for i in 0..n, j in i..n`). A zip is a
  tuple of iterables matched by a tuple pattern, so a comma never means two things: `for (x, y) in (xs, ys)`. Unequal lengths in a zip stop the
  program (a compile-time error when the lengths are known); an open range (`0..`) never ends, so it zips with anything.
- **The element's mode is on the binder.** `for x in xs` gives a read-only view of each element, `for inout x in xs` changes it in place, and
  `for move x in xs` consumes the collection. The marker is the one patterns use (section 37). The iterator borrows the collection, so changing
  the collection inside the loop is an error (removal goes through library methods such as `retain`).
- **`while` and `for { }`.** `while c` takes a `bool` or an `is` test (`while it.next() is .some(x)`, Rust's `while let`; a binding follows the
  `is` rules and `continue` evaluates the whole condition again). `for { }`, with no header, runs until a `break`. There is no `loop` keyword: after
  `for` a block can't start a pattern, so the two `for` forms are told apart at the first token. `while` stays a keyword of its own because a
  condition and a loop header both start with an expression or a pattern (a name, a tuple) and differ only at the `in`, which the matcher, never
  backtracking, can't wait for. There is no `do { } while c` (write `for { ...; if !c { break } }`), no `where` filter (write an `if`), no
  continue expression (Zig's `: (i += 1)`; a range covers counting), no `while.parallel` (a `while`'s iterations depend on each other through
  its condition) and no `#while` (compile-time code runs in the VM, so an ordinary `while` there works; `#for` exists only for unrolling).
- **Loops are values.** `break v` gives the loop a value. A `for { }` ends only through a `break`, so its type is the type of its `break` values,
  and `never` when it has none (`serve :: fn() -> never { for { handle(next()) } }`; code after it is unreachable, a warning). Either every
  `break` of a loop gives a value or none does. A `for` with a header or a `while` can also run out, so as a value it is `Option(T)`: `break v` gives `.some(v)` and running out gives `.none`, the rule that `if` without
  `else` follows for an expected `Option(T)` (section 31). There is no loop `else` (Python's `for ... else` reads as "if empty"); a fallback is a method on
  the optional or a `match`:
  ```text
  firstNeg: Option(i32) = for x in xs { if x < 0 { break x } }
  n := (for x in xs { if x < 0 { break x } }).or(0)
  ```
- **Labels**, as decided in section 31: `outer@ for ... { break@outer }`, `continue@outer`, `break@outer v`.
- **`#for`** runs at compile time over a tuple, a pack (section 34) or a comptime array (`#for f in T.Info.members`), one copy of the body per
  element, each checked with its own type: `#` for the reason it is on `#if` and `#match`.
- **Desugaring.** `for x in xs { body }` resolves `xs` through unified mode-polymorphic `Iterable($mode: Access = .in)` (`iter :: fn(mode self) -> Self.Iter`), `Shaped + Index` (counted loops over `0..shape[k]`, with `for &x in xs` / `for inout x in xs` using `Index(.inout)`), or directly as an `Iterator`:
  ```text
  it := xs.iter()                                   // unified `Iterable`: `.in` for `for x`, `.inout` for `for &x`/`for inout x`, `.move` for `for move x`
  for { match it.next() { .some(x) => body, .none => break } }
  ```
  A product nests the loops.

### Tensors

```text
for row in t { }                             // the leading dimension: each row is a view
for x in t.flat() { }                        // every element, in storage order
for ix in t.shape { t[ix] = 0 }              // a shape iterates its index tuples; `t[ix]` takes one
for (i, j) in t.shape { t[i, j] = i + j }
for (x, (i, j)) in (t.flat(), t.shape) { }   // an element with its index: an ordinary zip
for (v, m) in xs.lanes(Simd(f32, 4, Scalable = true)) { ys.store(v * 2.0, m) }   // vectors and their masks; the tail is masked
for tile in t.tiles(32, 32) { }              // views; edge tiles are smaller
```

- The order is row-major (the last index fastest); a view with strides iterates its own elements in that order. A shape iterating its index tuples
  lets code that is generic over rank (`Tensor($T, $S)`) loop without knowing the number of dimensions.
- An index from a range over a dimension (`for (i, j) in t.shape`, `for i in 0..t.len()`) is in range by construction: the compiler tells LLVM with
  `arith.assume_range` and the bounds check folds away.

### `for.parallel`

```text
for.parallel i in 0..n, j in 0..m { out[i, j] = a[i, j] * b[i, j] }

total := 0.0
hi := f32.min
for.parallel i in 0..n {
    t := x[i] * 2.0                          // private
    for.reduce {
        total += t
        hi = max(hi, x[i])
    }
}
for.parallel i in 0..n { if x[i] > 0 { for.reduce pos += 1 } }   // one statement needs no braces; a reduction may be conditional
```

- A variant of `for` (section 3): its iterations may run in any order and at the same time. It promises that no iteration reads what another
  writes. A variable declared in the body and a loop variable are private; an outer variable that is only read is shared as a read-only view; an
  element written at an index of the loop variables (`out[i, j] = ...`) is allowed when the writes are provably distinct; every other write to an
  outer variable is an error that suggests `for.reduce`. There are no OpenMP-style clauses: tuning is the `with` clause (below).
- `for.reduce` (a part of `for.parallel`, section 3) takes a block or one statement and is valid only inside a `for.parallel` body, including the
  blocks and sequential loops nested in it, not in a closure or an inner `for.parallel`. Every write to an outer variable inside it is a reduction:
  each worker keeps its own copy, initialized to the operation's identity (0 for `+`, the largest value for `min`), and the copies are combined
  at the end. A target has one operation across the loop, the operation is associative, and the target can't be read anywhere in the loop (its
  value in the middle of a parallel loop means nothing). An indexed target is an array reduction (`for.reduce hist[b] += 1`). It is not a
  critical section: nothing in it runs one worker at a time and nothing takes a lock. A dependence the compiler can't rule out (a write not indexed by the
  loop variables, a call with unknown effects) is an error that names it. The order of a float `reduce` is unspecified (it may be a tree), so the
  last bits can differ from a sequential sum, unless the loop asks for `deterministic` (below).
- It is a statement and has no value: iterations run in no order, so no `break v` can say which one gives it. (Whether `break` may stop a parallel
  loop at all is open, section 30.)
- It lowers to `affine.parallel` or `scf.parallel`, then vectorizes, maps to `linalg` where it can, and to a GPU kernel when targeted.
- A plain `for` is optimized too, but only in ways that keep its written order: it is never reordered across a float reduction or a visible effect.
  `for.parallel` is the permission, and the error when it can't be given.

### Tuning: `with`

```text
for i in 0..n with .{ unroll = 4 } { ... }
while it.next() is .some(x) with .{ unroll = 2 } { ... }
for.parallel i in 0..n with .{ grain = cfg.batch, schedule = .dynamic, vectorize = 8 } { ... }
for.parallel i in 0..n with .{ deterministic = true } { for.reduce sum += x[i] }
for.parallel row in t.rows() with fast { ... }               // a named options value
```

- A loop with a header (`for`, `while`, `for.parallel`) may end its header with `with` and an options value. It is the one place a loop is
  tuned: nothing in it changes what the loop means. `with` is a word of the loop's grammar, like `in`, so it is not reserved elsewhere; after
  the header the matcher expects `{` or `with`. The options expression follows the header rule (sections 31, 41): it takes no trailing
  closure, so the `{` after it is the body. `for { }` has no header and takes none, and `#for` is unrolled anyway.
- The loop decides the type, so the `.{ ... }` literal takes it from there: `for` and `while` take `LoopOptions`, `for.parallel` takes
  `ParallelOptions` (std, `loop.dk`). An option that doesn't apply is a type error: `with .{ grain = 64 }` on a plain `for` is "no field
  `grain` in `LoopOptions`". The split is set here and not on the iterable, so it can't be written where it means nothing.
  ```text
  LoopOptions :: struct {
      $unroll:    Option(u32) = .none,              // none: the optimizer decides
      $vectorize: Option(u32) = .none,              // lanes; none: the optimizer decides; 1 forbids it
  }
  ParallelOptions :: struct {
      using loop: LoopOptions,
      grain:          Option(usize)   = .none,      // the fewest iterations a task takes; none: adaptive splitting
      schedule:       Schedule = .adaptive,  // .adaptive (work stealing), .static (even blocks), .dynamic (chunks as workers free up)
      workers:        Option(u32)     = .none,      // the most workers this loop uses; none: the whole pool
      $deterministic: bool     = false,      // reductions combine in a tree whose shape depends only on the iteration count
  }
  ```
- `for.parallel` is **device-agnostic**: there is no `device` option on the loop itself. Execution placement is decided by the calling
  context — on CPU it dispatches to the runtime's work-stealing pool; inside `gpu.run { ... }` (section 52) it lowers to a `gpu.launch`
  kernel so the same algorithm runs on CPU or GPU without rewriting.
- A `$` field is known at compile time (section 19): `unroll`, `vectorize` and `deterministic` shape the code, so their values are
  literals or constants. `grain`, `schedule` and `workers` may be run-time values, so one literal can mix both (`grain = cfg.batch, vectorize = 8`).
- The workers come from the runtime's global work-stealing pool, one worker per core; an inner `for.parallel` runs its pieces as more tasks of
  the same pool. Choosing the pool (an executor in the context) waits for the async design.

*Not built yet:* walking a tuple of sequences (`for (x, y) in (xs, ys)`); index instead. An `unroll` or `vectorize` option takes the `Option` itself
(`.{ unroll = .some(4) }`). A member of a `#for` variable bound to a literal (`v.Type`) is not checked.

## 39. Enums

An enum is a tagged type: a value is exactly one of its variants. `union` is C's untagged overlay (section 4) and is never matched. The syntax is
Rust's, the names are Swift's (lowerCamelCase variants, section 2), and the layout is that of section 4.

```text
Color :: enum { red, green, blue }                 // unit variants; tags 0, 1, 2

Shape :: enum {
    circle(f32),                                   // a tuple payload: one or more types
    rect(f32, f32),
    poly { points: Vec(Point), closed: bool },      // a struct payload: named fields
    empty,
}

Optional :: enum($T: type) { none, some(T) }   // generic, like any type
```

- **Variants.** A unit variant (`red`), a tuple payload (`circle(f32)`) or a struct payload (`poly { points: Vec(Point), closed: bool }`).
  They are separated by commas, and a trailing comma is allowed. A variant may carry attributes (`@compiler(...)`, `@deprecated`).
- **Values and patterns** have the shape of the declaration, with `=` for fields as in struct literals and struct patterns (section 37):
  ```text
  s := Shape.rect(2, 3)
  t: Shape = .poly { points = pts, closed = true }  // `.name` takes the enum from the expected type
  match t {
      .circle(r)                     => ...,
      .rect(w, h)                    => ...,
      .poly { points, closed = true } => ...,
      .poly { .. }                   => ...,
      .empty                         => ...,
  }
  ```
- **Layout** is section 4: a tag and the payloads' storage by default (no niche), `enum: u8` names the tag type, `@repr(packed)`
  packs the tag into the payload's free patterns or spare bits. A variant's payload is a real struct, so a `match` on a place binds
  by reference.

### Explicit values: `name = X`

```text
Errno :: enum: i32 {
    ok    = 0,
    perm  = 1,
    noent,                 // 2: one more than the previous
    intr  = 4,
    again = 11,
    wouldBlock = .again,   // an alias: the same value, not a new variant
}
```

- `= X` is allowed only in an enum whose variants are all units (a C-like enum). A payload enum's tags are always the compiler's, so its layout
  stays free.
- `X` is a compile-time integer. A variant without one is the previous variant's value plus one (an alias doesn't count), starting at 0, as in C.
- The tag type, when not named, is the smallest integer that holds every value (signed when one is negative). A named tag type that can't hold a
  value is an error at the value.
- **One value, one variant.** Two variants with the same value are an error, because `from`, printing and exhaustiveness each need one name per
  value. A second name is an alias: `wouldBlock = .again` inside the enum is sugar for a constant in an `extend`
  (`extend Errno { wouldBlock :: Errno.again }`). It compares equal to `.again`, can be used as a pattern, prints as `again`, and a `match` that
  covers `.again` covers it. A `match` with an arm for both is a warning (the second is unreachable).
- Explicit values leave gaps, and `Option(E)` uses the first unused value as its none (section 4), so `Option(Errno)` is still 4 bytes.

### Backed by another type: `enum: T`

```text
Planet :: enum: str { mercury = "Mercury", venus }   // a variant that writes no value takes its name
Key    :: enum: char { quit = 'q', help = '?' }
Colour :: enum: Rgb { red = Rgb.{ r = 255, g = 0, b = 0 } }

Planet.venus.raw()                       // "venus"
Planet.from("Mercury")                   // Option(Planet)
```

- `T` is `str`, `char`, `bool` or a struct with `==`. No variant holds a payload; every variant but a `str` one writes its value; two variants
  can't have the same value. Only an integer enum can be `open`.
- A `char` or `bool` enum is still its tag (`raw()` is free). For `str` and structs the tag is the variant's place, and `raw()` picks the
  constant by it.
- All of `raw()`, `from`, `tag()` is library code (`core.enum`) over the type's record; the compiler only reads and checks the values and
  gives a variant's to compile-time code (`Variant.rawValue(E)`).

### Conversions

```text
n := e.tag()                             // the tag, of the enum's tag type; for every enum, payload enums too
v := e.raw()                             // a plain enum's value: its tag, or what `enum: T` writes
xs[Color.green.tag().to(usize)]          // an enum as an array index
e := Errno.from(n)                       // Option(Errno): none for a value that is no variant
e := unsafe { Errno.fromUnchecked(n) }   // from a tag; one that is no variant's is undefined behaviour

(\Shape.circle).tag()                    // a variant's tag without a value of it
e.name()                                 // the variant's name, on every enum
Color.count()                            // how many variants a plain enum has
Color.all()                              // each of them, a FixedArray in the order declared
Status.ok.to(u32)                        // a plain enum's value converted, where nothing is lost
Status.ok.to(u8, .try)                   // where it may not fit
```

*Not built yet:* an alias (`b = .a`) still makes a variant of its own, `from` of an open enum still gives an `Option`, and a constant holding a
generic enum's value (`F :: #run give()`) loses the type's arguments; `all()` of an enum with one variant fails, since arrays of values that
store nothing aren't lowered.

- `e.tag()` goes from an enum to its tag, an integer of the enum's tag type (`enum: u8`: a `u8`); every enum has it. An integer to an
  enum can fail, so it is `E.from(n) -> Option(E)`.
- Reflection gives the rest (section 25): `Color.Info.variants`, the count, each variant's name and value.

### Open enums: `@repr(open) enum: T`

A closed enum promises that only its listed values exist. That promise fails at a C boundary: a header lists some values, and a newer
library returns another. `open` says that more values may exist than are listed:

```text
// C: enum sig { HUP = 1, INT = 2, KILL = 9 };  a newer libc also returns 15
@repr(open) Signal :: enum: i32 { hup = 1, int = 2, kill = 9 }

match s {
    .hup  => ...,
    .int  => ...,
    .kill => ...,
    _     => print("signal {s.tag()}"),   // required: 15 lands here
}
x := Signal.from(15)                        // Signal, not Option(Signal): every i32 is a Signal
```

- A `match` on an open enum needs `_`, even when every listed variant has an arm.
- `from` can't fail. `Option(Signal)` has no free value, so it takes a separate tag.
- It is a representation word (section 3): it changes which bit patterns are valid. It needs a named tag type, since an open enum's values
  are those of its tag.
- A closed enum can't be the type of a C function's result or of a field of a `@repr(c)` struct read from C, since C could hold any value there. Take
  the integer and call `from`, or declare the enum `open`.
- It is also the answer to Swift's library evolution (`@frozen` and `@unknown default`): a library that will add variants exports an open enum,
  so its users already write `_`.

### Flags: a library type function

Flags are not a representation word. `std` builds them from the compiler's primitives (`open`, explicit values, aliases) with a type
function applied by `#[...]` (section 40):

```text
#[flags]
Perm :: enum: u8 {
    read,                          // input: bit 0, so 1 << 0
    write,                         // 1 << 1
    exec,                          // 1 << 2
    readWrite = .read | .write,    // an alias: a constant on `Perm`, the result, so `|` exists
}

p: Perm = .read | .write
p.contains(.write)                 // true
q := p & ~Perm.exec                // the operators are |, &, ^ and ~
for f in p { }                     // the set flags, lowest first
Perm.empty, Perm.all               // no flags; every declared flag
```

- `flags` takes the written enum as data and returns a new `@repr(open) enum: T` whose variant `i` has the value `1 << i`, plus the methods above
  (section 40 shows it). `Perm` binds to the result; the written enum has no name.
- In the input, a variant's value is its bit position, never a mask: a combination is an alias. The tag type must be unsigned with a bit for
  every flag; when not named it is the smallest that fits.
- The result is open, so bits that no flag names are kept (C sets bits a header may not list). `~` keeps them; `& Perm.all` drops them.
- A `match` compares whole values and always needs `_` (it is open). To test one flag, use `contains`. `Option(Perm)` takes a separate tag.

*Not built yet:* a struct payload (`poly { points: Vec(Point) }`); declare a struct and give it as the payload. `#[flags]` does not exist.

## 40. Compile-time code: quotes, insertion and `#[...]`

Code can be a value at compile time: built from a quote or a string, inspected through type information, and inserted. A transform of a
declaration (a flags enum, derived methods, a traced function) is an ordinary compile-time function in a library, not a compiler feature. There
is no macro language: the inside of a quote is ordinary code, and `#if`, `#for` and `#match` work in it as everywhere.

```text
#code { ... }  a quote: the code is a value, not run. Its type is Code, of any kind (Jai's Code)
#insert(e)     in a quote: e's value (a Code, an Ident, a type, a constant) goes in where it is written; elsewhere e is a Code, inserted here
#run e         compile time: run e now; put it in front of an expression or a block to run all of it
#[f, g]        above a declaration: apply the compile-time functions f, then g, to it
```

### Quotes and insertion

```text
answer :: #run fib(30)                            // a constant computed at compile time

#insert(bindings("vulkan.xml"))                   // at item level: every declaration the call returns

getter :: fn(name: Ident, T: type) -> Code {
    return #code { #insert(name) :: fn(self) -> #insert(T) { return self.#insert(name) } }
}
```

- A quote is parsed where it is written, with one grammar: a statement list. A declaration is a statement, a lone expression is that
  expression (a type is an expression), and a pattern is read from the expression it parses as (`.some(v)`, `a | b`, `_`; the cover grammar
  JavaScript and Rust use for destructuring). So a syntax error is reported at the quote, before it is used, and the language server works
  inside it. The code is checked where it is inserted, like code written there: that it fits the position (`c.kind()`) and its types. An error
  names both places (the quote's line and the insertion site).
- **Code from a string.** `Code.parse(s)` parses text built at compile time (bindings from an XML or JSON spec), as Jai's `#insert "..."`
  does. A parse error is reported at the call and at the line in the generated file. Quotes are the default; a string is for code whose shape
  only exists at build time. A quote and a string mix: `#code { extend Foo { #insert(Code.parse(text)) } }`.
- Code inserted where a type is expected is that type, so a function returning `type` can return a quote.

### `Code` and code parameters

`Code` is an opaque compiler id (`@compiler(Code) Code :: struct.opaque`, in `syntax.dk`): it holds parsed syntax of any kind, and the same type
is a quote, a `fn.syntax` capture and what a form's builder returns. Its members are `kind()` (a `Category`), `text()` (the source as written),
`span()` and `Code.parse(s)`; a `Span` has `file()`, `line()` and `col()` for messages. Only compile-time code has one (section 4).

Code that transforms code (a block hook, section 5; a meta function that reads what was written) reads its structure through a small
syntax view, before anything is checked:

```text
c.statements() -> Slice(Code)                  // the statements of a block, in order
c.form()       -> Form                    // what one statement or expression is
Form :: enum.comptime {
    expr(Code),                           // an expression used as a statement
    decl(Code),                           // `x := ...`, `x :: ...`
    ifElse(Code, Code, Option(Code)),            // condition, then, else
    forIn(Code, Code, Code),              // pattern, iterable, body
    whileLoop(Code, Code),
    matchOn(Code, Slice(Code)),                // scrutinee, arms
    call(Code, Slice(Code)),                   // callee, arguments
    other,
}
```

It is a curated set, like the typed `Node` of `frontend-meta.md`: the compiler's own syntax maps onto it, so code that uses it survives
changes to the compiler's tree.

A parameter of type `Code` receives its argument as code: quoted, not evaluated.

```text
// std: assert.dk
assert :: fn(cond: Code, message: str = "", labels: Slice(Label) = []) -> Code {
    msg := if message.len() == 0 { "assertion failed" } else { "assertion failed: {message}" }
    return #code { builtin.assert(#insert(cond), #insert(msg), loc = #insert(Loc.of(cond.span())), labels = #insert(labels)) }
}

assert(i < self.len)                                 // run time: = builtin.assert(i < self.len, "assertion failed", loc = <the span of i < self.len>)
#run assert(sizeOf(RelPtr(i32)) == 4, "transparent") // compile time: the expanded assert runs now
```

- **A call to such a function is `#insert(f(#code { arg }, ...))`.** It runs at compile time at each call, and the call is replaced by the code it returns,
  before anything else sees the call: `#run assert(c)` runs the expanded assert, so one `assert` checks at run time or at compile time, and a
  failure while running at compile time is a compile error. There is no `staticAssert` and no `#assert`.
- **The body runs at compile time; only what it returns is inserted.** Everything before the `return` runs once per call site, so `assert`
  builds its message as one constant, and a passing assert costs one compare and branch. The place is not text: the op is tagged with the
  condition's span (`loc`, the IR's capture table, `panics.md`), and the report draws that source with the condition marked, then the stack. A body with no
  result inserts nothing: an `if !#insert(c) { ... }` written straight in the body runs while compiling (Jai's `#expand`, where the body itself is
  pasted in, is not the rule).
- Every parameter of such a function is a compile-time value: a `Code` parameter gets the quoted argument, the others must be known at compile
  time (`message` above is a compile-time string; a message with run-time values waits for interpolated strings to reach `cf.assert`'s format arguments).
- **`builtin.assert(c, msg, loc = span)` is `cf.assert %c, "msg" ~t`, with `~t = [whole = loc(span)]`:** the failure path is cold and stops the
  program with the message and the marked source, in the VM and in native code.
- The argument keeps the caller's scopes (hygiene, below). Splicing it twice evaluates it twice; to evaluate once, bind it: `v := #insert(c)`.
- To get the code as a value instead of the expansion, call the function from compile-time code with an explicit quote: `c := assert(#code { x })`.
- The same covers `dbg(x + 1)` (prints `x + 1 = 4`), `assertEq(a, b)` (prints both sides) and a log call whose argument is evaluated only when
  the level is on. `fn.syntax` is still the tool for new grammar; a code parameter is for the ordinary call syntax.

### `#run`

`#run` is in v1: `assert` checks at compile time through it (above). Written in front of an expression or a block, it runs that code at
compile time, with nothing to balance.

```text
answer :: #run fib(30)
size   :: #run sizeOf(Header) * 4         // the whole expression

table :: #run {                           // several statements: `return` says the value, as in a `fn` body
    t: FixedArray(u8, 256) = ---
    for i in 0..256 { t[i] = crc(i) }
    return t
}
one :: #run { fib(30) }                   // one expression is the value (`return fib(30)` is the same)

#insert(bindings("vulkan.xml"))           // at item level: the declarations it returns are inserted
#run { check(Config); log("built") }      // at item level, a block run for its effects only
```

- **`#run` takes the whole expression to its right**, as `return` does, so putting it in front always means "run all of it". A part is run
  in parentheses: `#run a + b` runs `a + b`, and `(#run a) + b` runs only `a`.
- **`#insert( )` is the only splice.** Inside a quote, `#run` runs while the code is being built and is not a splice; the hygiene rules below
  speak of `#insert( )` alone. A splice is always parenthesized, so it takes exactly what is inside.
- `#code { }` is never run: it is the quote.
- **One word per job.** `#insert( )` and `#code { }` are gone (E306, with a fix): `#insert( )` meant "run now" in code and "splice" in a quote, so the same text
  changed meaning when a quote was put around it.

### Applying a function to a declaration: `#[...]`

`#[f] X :: v` is sugar. The plain spellings stay valid, so the sugar is never the only way:

```text
#[trace, memoize]
parse :: fn(src: str) -> Ast { ... }
// is exactly
parse :: memoize(trace(fn(src: str) -> Ast { ... }))

#[flags, debug]
Perm :: enum { read, write, exec }
// is exactly
Perm :: flags(enum { read, write, exec })
#insert(debug(Perm))
```

- **The return type decides the role.** A function that returns the same kind it takes (a type for a type, a function for a function)
  **replaces** the value, and the name binds to the result. A function that returns `Code` **adds** its code right after the declaration.
- **Order is left to right**, as read: `#[f, g]` applies `f`, then `g` to the result, and each sees what the ones before it made (`debug`
  above sees the flags enum, not the input).
- **Arguments** follow the declared value: `#[retry(times = 3)]` is `retry(v, times = 3)`, with the ordinary call rules.
- **What a function accepts** is said by `where` or a trait, over the input's type information (section 25). There is no separate view of a
  declaration: the type record is the description.
- **Nothing is edited in place.** The input is sealed (its layout can be read freely, with no cycle), and a different shape is a new value built
  from it. A function is wrapped, never changed inside, which covers trace, timing, memoize, retry and contracts; whatever truly needs the
  inside of a body is a `fn.syntax` form. The input has no name after a replace; to keep it, name it first (`rawParse :: fn ...`, then
  `parse :: trace(rawParse)`).
- `@name` stays a property the compiler reads, and no user code runs for it (section 3).

```text
// std: flags (section 39)
flags :: fn($E: type) -> type
where E.Info is .variants(v) && !v.hasPayload() {
    return #code {
        @repr(open)
        enum: #insert(flagTag(v)) {
            #for (x, i) in (#insert(v.variants), 0..) { #insert(x.ident) = #insert(1 << i) }
        }
    }
}

// std: a derive, from the record's members
debug :: fn($T: type) -> Code where T.Info is .record(_) {
    return #code {
        extend #insert(T) {
            debug :: fn(self, w: inout Writer) {
                #for f in #insert(T.Info.members) { w.write(#insert(f.name)); self.#insert(f.ident).debug(w) }
            }
        }
    }
}

// std: a wrapper; the inliner removes the extra call
trace :: fn(f: $F) -> F where F.Info is .function(_) {
    return fn(...args: F.Params) -> F.Result {
        log("enter {F.Info.name}")
        defer log("leave {F.Info.name}")
        return f(...args)
    }
}
```

### Hygiene

Every identifier carries the scopes it was written in, and a quote adds its own (Racket's sets of scopes). A name resolves only to a declaration
whose scopes it can see, so equal text is not the same name.

- **Locals a quote declares are fresh.** They can't capture or shadow the user's names:
  ```text
  swap :: fn(a: Ident, b: Ident) -> Code { return #code { tmp := #insert(a); #insert(a) = #insert(b); #insert(b) = tmp } }
  tmp := 1; x := 2
  #insert(swap(tmpId, xId))                    // the quote's tmp is not the user's: the swap works
  ```
- **Members and item-level declarations keep their names**, since making them is the point (`#code { extend #insert(T) { contains :: ... } }`,
  `#code { appleCount :: 0 }`). This is Rust's split. Two expansions that declare one item-level name are the ordinary duplicate error.
- **Free names in a quote resolve where the quote is written**, so `log` in std's `trace` is std's `log` whatever the user has in scope.
- **Spliced code keeps its own scopes:** a user's body spliced into a quote still sees the user's names, not the quote's.
- **`break` and `continue`** in spliced code bind to the nearest construct in their own scopes, so a quote's loop is invisible to them, and
  `break` means what it meant where it was written. A quote's labels are fresh; a user's label can be spliced in.
- **Three ways out:**
  ```text
  `it                                     // the insertion site's `it`, to use or declare (Jai's backtick)
  Ident.make("get{f.name.capitalized()}") // a computed name at the insertion site
  Ident.fresh("cache")                     // a unique name nobody can write: cache$1, cache$2, ...

  each :: fn.syntax(each, xs: .expr, body: .block) -> stmt {
      #code { for `it in #insert(xs) { #insert(body) } }    // the user's block sees `it`
  }
  each nums { print(it) }
  ```
- **String code is not hygienic**, as in Jai: every name in `Code.parse(s, ...)` resolves at the insertion site, and its locals can capture.
  `Code.parse(s, .stmt, scope = .caller)` resolves in the caller's scope instead (Jai's `#insert,scope()`), for a function that inserts on someone
  else's behalf.
- **Nested quotes** are allowed. `#insert( )` belongs to the innermost quote and is evaluated when that quote is built; an outer value reaches an inner
  quote as an ordinary value captured by the generated code. There is no level syntax.
- **`fn.syntax` forms follow the same rules**: a form's builder returns a quote, and a desugaring's own names (the `it` of a `for`) are fresh.

### Generated files

Every insertion is written to a file, as in Jai, so it can be read, stepped through and compared:

```text
.build/generated/user/perm.dk.gen.dk

// generated: do not edit
// #[flags] at user/perm.dk:12:1  (std/flags.dk:4)
@repr(open) Perm :: enum: u8 { read = 1, write = 2, exec = 4 }
extend Perm { ... }
```

- One file per source file; each insertion has a header naming its site and the function that made it. The output is formatted and
  deterministic: the same input gives the same bytes.
- It is valid source and parses again. A fresh name is printed as `tmp$1` (`$` may continue an identifier, section 2); diagnostics show `tmp`
  with a note naming the quote that declared it.
- Diagnostics, stack traces and the debugger point at the generated lines (the line table maps to the file), with the insertion site as a
  note through the inline-callsite chain. Go-to-definition on `Perm.contains` opens the file, and hover names the function that made it.
- The files are output only: an edit does nothing and is reported when the file is written again. `dark expand file.dk` prints them without
  building, like `cargo expand`.

### What type information needs

The record of section 25 is what these functions read. It needs: `open` on an enum (in `VariantsExtra`, read as `v.isOpen()`, next to `v.hasPayload()`), a member's name as an `Ident` (`f.ident`,
for `self.#insert(f.ident)`), and `Params` and `Result` as types on a function type. `memoize` checks the inferred purity of the function it wraps (section 43).

## 41. Closures

A closure is a block or inline function that runs later. The syntax keeps the parser's rule (decided at the next token); the captures follow Rust.

```text
{ |a, b| a + b }                          // explicit parameters in pipes: types come from the expected function type
{ |x: i32| -> i32 x * 2 }                 // written types, when nothing is expected
{ print("hi") }                           // 0-arg shorthand: a plain block is a closure where `fn() -> R` is expected
pairs.sort { $0.key < $1.key }            // Swift/Kotlin-style positional shorthand (`$0`, `$1`, ...)
users.map(\.name)                         // key path shorthand (section 25), replaces `.name`
lines.map(parseLine)                      // a function where a function is expected
params.map(fn(p) = p.name)                // inline anonymous `fn` (single-expression)
f := fn(x: i32) -> i32 { return x * 2 }   // inline anonymous `fn` (multi-statement block requires `return`)
task := move { send(buf, count) }         // owns its captures
```

**A closure that moves a captured value has it once.** It may be called, bound to a local, or given where a `fn.once() -> R`
is wanted (a parameter written `move f: fn.once()`, a field, a result). Where a plain `fn()` is wanted it is refused
(`E329`): that could be called again. A second call is a use after move. A call of a `fn.once` held in a field or an
element uses up the variable that holds it.

**A function type keeps each parameter's mode**: `fn(inout T)`, `fn(out T)` and `fn(move T)` are three different types,
and none is `fn(T)`. A function or closure goes only where its own modes are written, and a call through a value marks
its arguments as a direct call does (`f(&x)`). A closure literal takes the modes of the type it is written for, so
`{ |v| v += 1 }` and `{ $0 += 1 }` may assign where `fn(inout i64)` is wanted. An `out` parameter of a closure has to be
written on every way out of its body.

### Syntax

- **`{ |params| body }`.** A block can't start with `|` (it is never a prefix operator), so `{ |` is a closure at the second token. Swift's
  `{ a, b in ... }` is not used: it is decided only at `in`, an arbitrary distance on, and `in` is already a mode and the loop's word.
- **Swift/Kotlin-style shorthand `{ ... }`** where a function type is expected (a call argument, a trailing closure, a field, an annotated variable):
  - **Positional parameters `$0`, `$1`, ...** (`pairs.sort { $0.key < $1.key }`, `xs.map { $0 + 1 }`): `$` never starts an identifier and a
    binder needs one after it (`$T`), so `$0` is unambiguous. Positional parameters are only valid inside shorthand `{ ... }` closures (not
    inside `{ |...| ... }`, `fn(...)`, or outside a closure — `E325`).
  - **0-parameter shorthand `{ work() }` / `{ 42 }`**: a plain `{ ... }` block with no `$0`/`$1` fits a 0-parameter `fn() -> R` where expected
    (`spawn { work() }`, `f: fn() -> i32 = { 42 }`). Anywhere else, `{ a := 1; a + 2 }` evaluates eagerly as a block expression.
  - **No implicit parameter-name capture.** Parameter names from an expected `fn(...)` type are never injected into a closure's scope, keeping
    `Type::Fn` decoupled from parameter names. Use `|a, b|`, `fn(a, b) = ...`, or `$0`/`$1`.
- **Inline anonymous `fn(...)` expressions.** Both `{ ... }` closures and inline `fn` expressions are supported:
  - Single-expression `fn(p) = p.name` or `fn(x: i32) -> i32 = x + 1` (parameter types may be omitted when an expected function type or
    left-to-right generic call provides them).
  - Multi-statement `fn(x: i32) -> i32 { return x + 1 }` or `fn(x) { return x + 1 }`.
- **Return semantics.**
  - Closures (`{ |...| ... }`, `{ $0 + 1 }`, `{ 42 }`), single-expression `fn(...) = expr`, and `if`/`match` blocks yield their last
    expression by the `;` rule of section 31.
  - Multi-statement `fn(...) { ... }` blocks (both top-level and inline) require an explicit `return` for non-`()` return types.
- **Trailing closures (anonymous, named, and multi-trailing).**
  - A `{ }` right after a call's arguments binds to its last parameter (`xs.sort { $0 < $1 }`, `spawn { work() }`).
  - **Named & multi-trailing closures** use `<param> = { ... }` (consistent with named arguments), comma-separated for multiple trailing closures:
    ```text
    xs.sort by = { |a, b| a > b }
    combine(10, 20) first = { |x| x + 1 }, second = { |y| y * 2 }
    b.apply by = move { |x| x + k }
    ```
  - Trailing closures are not taken in an `if`, `while` or `match` head, or a loop clause (sections 31, 37, 38).
- **Member projection via KeyPaths.** Use KeyPath shorthand (`users.map(\.name)`) where a one-parameter function is expected rather than `.name`
  (leaving `.name` unambiguously for implicit enum variants).
- **Function references.** A function or method goes where a function is expected (`lines.map(parseLine)`, `points.map(Point.norm)`),
  and so does an operator (`fold(xs, 0, +)`, section 22). A bound method is `a.add(..)`, and a partial call `clamp(_, 0, 255)`
  (section 21).

### Captures & Escape Rules

- **Inferred by use (when no `[...]` list is written).** Each captured variable gets the weakest mode its uses need: only read is `in`,
  changed is `inout`, moved inside is `move`.
- **Explicit capture lists (`{ [captures] ... }`, Swift-style placement with C++ closed semantics):**
  ```text
  cb1 := { [] |x: i32| x + 1 }                        // strictly captureless (`E328` if any outer local is used)
  cb2 := { [move buf, in cfg] |x| x + buf.len() }     // closed: only `buf` and `cfg` may be captured
  cb3 := { [move buf, n = x + 1] $0 + n }             // init/rename capture + positional shorthand
  cb4 := { [.., move buf] |y| y + cfg.k + buf.len() } // `..` allows unlisted locals to use default capture rules
  arr.forEach { [&sum] |x| sum = sum + x }            // explicit mutable borrow (`inout sum` or `&sum`)
  ```
  - Inside `[...]`: `move x` moves/copies `x` into the closure; `in x` explicitly borrows read-only; `inout x` / `&x` explicitly borrows
    mutably; `name = expr` evaluates `expr` in the enclosing scope and stores the result as an owned closure field; bare `x` snapshots a copy
    if `Copy` or borrows `in` otherwise; `..` opts back into default capture for unlisted locals.
  - **`move { ... }`** is shorthand for capturing every referenced outer local by value (`move` / copy).
- **Escape & lifetime rules (`E330`, `E372`, `E176`):**
  - `inout` captures always borrow the caller's stack slot and **cannot escape** their defining scope.
  - `in` captures borrow without copying when non-escaping; when a closure escapes, `Copy` `in` captures auto-copy into the closure's value
    environment, while non-`Copy` `in` captures are an error (`E330`) suggesting `move` or `.clone()`.
  - A borrowing closure (one whose environment lives on the stack because it borrows a local) cannot leave its function (`E372`, pointing at
    where the local is declared, where it is borrowed, and where it escapes), nor can what it borrows end (drop, move, region end, or reset)
    while the closure is still used (`E176` / `E324`). Reads and writes to the borrowed local remain allowed while the closure is live.
  - A closure written `move { ... }` or with only by-value captures (such as `[move x]`) allocates its environment on the heap when coerced
    to `fn(...)`, so it **can escape** its defining function (returned, stored in a struct, or spawned on a thread).

### Types & Representation (3-Tier Model)

Capture mutability is controlled directly by Dark's existing `in` / `inout` / `move` parameter modes — no separate `Fn` / `FnMut` / `FnOnce` traits:

| Parameter mode | Allowed captures | Typical APIs |
|---|---|---|
| `in f: ...` *(default)* | Read-only captures only (`E329` on mutating or consuming capture); borrows the closure without taking ownership | `map`, `filter`, `sortBy`, `for.parallel` |
| `inout f: ...` | May mutate captured locals (`forEach`, stateful callbacks); inline `{ ... }` literals omit `&`, named closure locals write `&cb` | `forEach`, `inspect`, stateful generators |
| `move f: ...` | One-shot consuming call; takes ownership and may `move` non-`Copy` captures out | `unwrapOrElse`, `mapErr`, thread spawn |

Three runtime representations with automatic one-way coercion:
1. **Concrete value closure (`some fn(A) -> R`):** unique anonymous inline struct holding captures directly (`0 B` if captureless, inline
   `N B` when capturing). Direct monomorphized calls, zero heap allocations, dropped field by field, **escapes safely by value**
   (`makeAdder :: fn(k: i64) -> some fn(i64) -> i64 = move { $0 + k }`). Coerces to `fn(...)` through a forwarder.
2. **Owned closure (`fn(A) -> R`):** uniform 16-byte `{ code, env }` pair, **not copyable**. The environment's first member is its drop
   function (null when nothing is owned, e.g. for stack-borrowing closures or captureless closures). When the `fn` value is dropped, it runs
   that drop function to drop any by-value captures and free its heap environment. A borrowing closure uses a stack environment and cannot
   escape (`E372`); a `move` closure (or one with only by-value captures) uses a heap environment and may escape freely. A closure literal
   that owns nothing gets no drop. A struct field declared `in fn(...)` only borrows the closure (dropping the struct does not drop it); an
   unqualified `fn(...)` field owns it and cannot be initialized from a borrowed `in` parameter.
3. **Thin function pointer (`fn.thin(A) -> R`, or `cc = .c`):** 8-byte raw pointer with no captures and no environment pointer (copyable).
   Captureless closures and plain functions coerce directly.

### Control

- `return` leaves the closure: it is a function boundary. `break` and `continue` can't leave it, and a label outside it can't be named from
  inside (section 40's rule for spliced code is the same).

## 42. Errors: `Result(T, E)`

An error is a value. A function that can fail says so in its result type, and the caller sees every call that can fail. There are no
exceptions, no unwinding and no hidden control flow: a failure is returned like any result.

```text
parse :: fn(src: str) -> Result(Ast, ParseError)
load  :: fn(path: str) -> Result(Config, IoError | ParseError)

load :: fn(path: str) -> Result(Config, IoError | ParseError) {
    text := readFile(path)?                      // an IoError returns from load, widened into the union
    ast := parse(text)?
    return .ok(Config.from(ast))
}

cfg := load("app.cfg") ?? Config.default()       // a fallback value
cfg := load("app.cfg") ?? { |e|                  // handle it: diverge, or give a Config
    log("using defaults: {e}")
    Config.default()
}
match load("app.cfg") {
    .ok(c) => run(c),
    .err(e) => report(e),
}
```

### The type

- **`Result(T, E)`** is a library enum, so it is matched, stored and passed like any enum (sections 37, 39):
  ```text
  @compiler(Result)
  Result :: enum($T: type, $E: type) { ok(T), err(E) }
  ```
  The binding is how `?` and `??` find it. It is written by its name; the compiler still accepts `T ! E` for it, and `std.cli` uses that.
- **It is not the union `T | E`.** The tag keeps the sides apart whatever the types are: `Result(i32, i32)` has `.ok(3)` and `.err(3)`, where
  `i32 | i32` collapses to `i32`. In generic code `T` may equal `E`, and `?` must still know which side is the failure.
- **A union on the error side** groups several error types: `Result(Config, IoError | ParseError)`. Every member must be an `Error` (below). Matching the union needs the type pattern of
  section 37 (open item 31).
- **The error types are written, never inferred.** A signature says exactly what can come back, so a change in a body never changes what its
  callers must handle.
- **`Result(T, never)` is `T`.** An error type with no values means the failure can't happen: there is no `.err`, the layout is `T`'s, and no `?` is
  needed. This is what Swift's `rethrows` does, with no keyword: a higher-order function carries its argument's error type, and an argument
  that can't fail makes the whole call unable to fail.
  ```text
  map :: fn(xs: Slice($T), f: $F) -> Result(Vec(F.Ok), F.Err) where F: Fn(T) -> Result(F.Ok, F.Err) { ... }

  ys := xs.map { $0 * 2 }          // the closure gives i32 (= Result(i32, never)): ys is Vec(i32)
  zs := xs.map { parse($0) }?      // the closure gives Result(Ast, ParseError): so does map
  ```
- **A result must be used.** Dropping a `Result(T, E)` on the floor is an error; `_ = f()` discards it on purpose.

### The operators

- **Postfix `?`** gives the `ok` value, or returns the error from the enclosing function (a closure is a function, section 41). The function's
  error type must be the same, or conform to `From` of it (`extend AppError: From(ReadError) { from :: fn(e: ReadError) -> Self = ... }`).

*Not built yet:* widening into a union (`A | B`), converting to `Dyn(Error)` at a `?`, `Option.okOr`, and the error for a discarded `Result`.
- On an `Option(T)`, postfix `?` returns `none` from a function that returns an optional. Turning a none into an error is written:
  `x.okOr(NotFound{ key })?`.
- **`a ?? b`** gives the `ok` (or `some`) value of `a`, else `b`. `b` is evaluated only when needed, and may be `never` (`?? return`,
  `?? break`). It is `if a holds a value { it } else { b }`, so what `b` moves is moved only where `b` runs, and is
  dropped as usual where it does not.
- **`a ?? { ... }`** and **`a ?? { |err| ... }`** run the braces when `a` fails, and give their last expression. `|err|` names the error of a
  `Result`; on an `Option` there is none, and it is an error. The braces have no positional parameters: `$0` there is an
  error (a closure nested inside has its own).
- **`$err`** is that error's short name, anywhere on the right of a `??` of a `Result`: `x ?? return .err(.config($err))`. With `??` inside
  `??`, the innermost one's. It does not reach into a closure written there: name the error with `{ |err| ... }` and capture that.
- **It follows the left side's mode,** for a value that has a destructor. Of a value you own (a local, a `move` parameter), `??` takes
  the value out, and the left side no longer has it. Of a borrowed parameter, `a ?? ...` is a part of `a`, as a field is: it can be read
  in place (`(r ?? return 0).*`, passed to a borrowing parameter) but not bound, stored, returned or moved. A `match` of a borrowed
  value whose arms each leave or give what their pattern bound is a part of it in the same way. *(Not yet: writing through
  an `inout` one, and a new value as the fallback of a borrowed one, which has no owner to drop it; leave with `return` instead.)*
- **The braces after `??` are a block, not a closure**, though they are written as one. They run where they stand and can't be stored or run
  later, so `return`, `break` and `continue` in them mean what they mean around the `??`: `a ?? { return 4 }` leaves the function, as
  `a ?? return 4` does (Kotlin's inlined lambdas). To leave only the braces early, label them and `break@name v` (section 44).
- It is the one fallback operator: there is no `e else |err| { ... }`, and `else` belongs to `if`. A function value to call on failure is
  called in the braces (`a ?? { |err| recover(err) }`).
- **`defer.err`** (later: not in v1, section 44) runs only when its scope is left with an error (through `?` or a `return .err(...)`), innermost first with the ordinary
  `defer`s: undo work that is only kept on success. `defer.err |e| log(e)` sees the error. It is a variant of `defer` (section 3).

### `Error`

- `Error` is a trait: a type that describes a failure. It requires `writeError(self, w: inout Dyn(Writer))` and provides `source(self) ->
  Option(Dyn(Error))` for a cause chain (default none), and `show`, so `{e}` prints that text (section 46). An enum of failure cases is the usual error type:
  ```text
  IoError :: enum { notFound(String), denied, interrupted, other(i32) }
  extend IoError: Error { writeError :: fn(self, w: inout Dyn(Writer)) { ... } }
  ```
- **`Dyn(Error)`** is the erased error (section 20) for code that only reports: `main :: fn() -> Result((), Dyn(Error))`. Any `Error` converts to it at a
  `?`. An owned one needs the owning box (open item 17).
- A `main` that returns an error prints its message and cause chain and exits with a failure status.

### Lowering

- A result is a plain enum value in the IR: `?` is a `match` that returns on `.err`, and the error branch is marked cold. No unwinding tables,
  no landing pads, and the VM and the JIT need nothing new. With `Result(T, never)` the match is gone, since the type is `T`.
- **Error return traces** (proposed, debug builds only): each `?` that passes an error on records its site in a per-thread ring, so a report
  shows the path the error took without a stack capture at the failure. Release builds record nothing.

## 43. Function facts, not an effect system

There is no effect syntax. What a function does besides returning (fail, allocate, do I/O, suspend, read the context, write globals) is a
fact the compiler infers from its body and writes into the IR, where the optimizer and the checks read it.

- **Failure is the one effect in the type**, as `Result(T, E)` (section 42), because the caller matches on it: it is a value, not a fact.
- **Inferred bottom-up** over the call graph, per function and per instance of a generic one: pure, reads memory only, allocates, does I/O
  (the capabilities of section 23, whose static effects are these facts), suspends, uses the context (section 26), may not return. The names
  of the attributes are open. A cycle in the call graph is solved together.
- **Stored in the IR** as function attributes, so a `.dilm` carries them and a caller in another unit sees them without the body.
- **Written only where there is no body to read**: a bodiless `@compiler` declaration, an extern, a bodiless `fn.ir`. They state their facts
  as attributes, as they already state their modes and whether they are `@contextless` (section 26).
- **Written on a function type** where a call is indirect and the body can't be seen: a pointer or an erased closure (`in Dyn(Fn)`) is assumed
  to do anything, unless its type states the fact, as `@contextless fn(...)` states that there is no context. A generic `$F` is specialized, so it sees the real closure and needs
  nothing.
- **Stated on a library item** (optional): an attribute that promises a fact. The body is checked against it, and a change that breaks it is an
  error in the library, not in a distant caller.
- **Checked where a guarantee is needed**: compile-time evaluation (`#insert( )`, `#run`, section 40) and its caching, `fn.syntax` and trait bodies
  (section 13), GPU kernels, `for.parallel` bodies (section 38), `memoize`. The error names the chain: "`f` is not pure: it calls `g`, which
  calls `print` (io)".
- A library that stops being pure changes its `.dilm` hash, so its dependents are checked again (section 16).

### `pre`: what a caller owes

Between the signature (after `where`) and the body, any number of `pre cond` clauses:

```dark ignore
width :: fn(r: Range, limit: i64) -> i64
where Copy(Range)
pre r.ordered()
pre r.hi <= limit
{
    return r.hi - r.lo
}
```

`cond` is any `bool` expression over the parameters and what is in scope (`context` included). It is checked on entry, in every build and
whatever its safety checks are, unless the build says `contracts = .off` (`w.setContracts(.off)` in `workspace.dk`, `--contracts off` for one
build); the verifier may drop a check it has proved. `pre` is a word only there. A body written `= expr` takes
clauses too: `half :: fn(n: i64) -> i64 pre n > 0 = n / 2`.

`post cond` is what the function owes, with `result` naming the returned value. It is checked wherever the function returns (`return`, `?`, the
last expression), and cannot name a parameter passed by `move`.

```dark ignore
absIt :: fn(n: i64) -> i64
post result >= 0
{
    if n < 0 { return -n }
    return n
}
```

`old(e)` in a `post` is the value `e` had on entry: `post n == old(n) + 1` for an `inout n`. What it keeps is a copy made on entry, so `e`
is a plain value (not a view or an owner), and cannot name `result` or another `old`.

`forall(a..b) { |i| c }` and `exists(a..b) { |i| c }` (`std.core.assert`) say that `c` holds of every, or of some, `i` of the range. They are
loops, so a clause that uses one costs as much as the loop.

```dark ignore
push :: fn(inout self, x: i64)
post self.len() == old(self.len()) + 1
```

A declaration with no body (a trait requirement, `@compiler`, extern) takes clauses that are comparisons with constants joined by `&&`
(`fn(self, n: i64) -> i64 pre n > 0`); a trait method's are inherited by its implementations, by parameter position.

## 44. Line ends and jumps

There is no required `;`. The parser decides where a statement ends, because it knows what the construct it is in can take next; the lexer
only records where lines break.

### Where a statement ends

- **The lexer records a newline-before flag** on each token, next to the space-before flag that `.glued` and fixity read (section 22). It
  inserts nothing, so the lexer still never consults the grammar.
- The parser looks at the flag in one place: a token that starts a new line, when the expression or statement before it is complete.
  1. **Inside `( )` and `[ ]` a line end means nothing**: an argument list or an array literal spans lines freely. Inside `{ }` it counts.
  2. **An incomplete expression continues.** After a binary operator, `,`, `=`, `(` or `:`, the next line is the rest of it.
  3. **An operator continues by its fixity** (section 22's whitespace rule, where a line end is whitespace): infix (`+ b`, `?? x`, `&& y`)
     and a leading `.` (a method chain) continue the line; prefix (`-b`, `!ok`) starts a new statement. Any other token that can start a
     statement ends it: an identifier, a literal, a keyword, `(`, `[`, `{`.
  4. **The open form decides the rest.** A token on a new line that the enclosing form expects next (`else` after an `if`'s block, `=>` after
     an arm's pattern) continues that form, so there is no list of continuation words. The matcher already has the expected tokens at each
     position; the expression parser stops at them.
  5. **An optional value doesn't start on a new line.** `return`, `break` and every `.opt(.expr)` take a value only from their own line.
  6. **`;` stays** to put two statements on one line (`a(); b()`). Only a written `;` discards a block's last value (section 31); a line end
     never does.

```text
total := items
    .filter { $0.ok }           // `.`: continues
    .map(.price)
    .sum()
sum := price
    + tax                       // `+ ` is infix by its spaces: continues
port := config.port
    ?? return .err(Missing)     // continues
if c {
    a()
}
else {                          // `` `if` `` expects `else`: continues
    b()
}

x := f
(a, b) = pair()                 // `(` on a new line is not a call: two statements
return
compute()                       // a bare return, then a statement: warning, unreachable
```

### What the rules forbid

The two readings of a line only collide for a token that can be both prefix and infix. The language removes the cases where the wrong one
would still be valid code:

- **No unary `+`** (it does nothing), and **no `++` or `--`** (`x += 1`).
- **An operator expression is never a statement on its own.** Its value is its only purpose, so a prefix or binary operator expression whose
  value is dropped is an error, with a help that names the fix:
  ```text
  x := a
  -b              // error: the value of `-b` is unused
                  //   help: to continue the line above, write the operator at its end: `x := a -` (or `- b`, with a space)
  ```
- The rest are errors already: `(x)` and `[1, 2]` on their own are unused values, and the line before them is a bare function value (section 21)
  or a call missing its closure. A new line that starts with `(a, b) = pair()` is an assignment, which is what it means.

### Jumps: `return`, `break`, `continue`

They are the compiler's, not forms, because rule 5 is about line ends. Each is an expression of type `never`, so it fits where a value is
expected (`x ?? return .err(e)`, `f() ?? { |e| return .err(e) }`, a `match` arm).

```text
return              return v
break               break v               break@outer          break@search v
continue            continue@outer
```

- `return` leaves the innermost function or closure (section 41). With no value it returns `()`, or `none` for an optional result.
- `break` leaves the innermost loop, `break@name` the loop or block labeled `name` (section 31). `break v` gives the loop's value
  (`.some(v)`, section 38) or the labeled block's.
- `continue` goes to the next iteration of the innermost loop, `continue@name` of the labeled loop. A label on a plain block can't be continued.
- The `@` is glued to the keyword and the label (section 31). An unknown label is an error with a did-you-mean; `break` outside any loop or
  labeled block is an error.

### `defer` (built)

```text
f := File.open(path)
defer f.close()                 // a statement or expression
defer {                         // or a block (may contain nested `defer`s)
    log("leaving")
    stats.record()
}
```

- **Runs at scope exit in LIFO order**, however the scope is left: falling off the end, `return`, `break`, `break@label`, or `continue`.
  Trailing block values, `return expr`, and `break expr` evaluate (and move) their result *before* running `defer`s. Code inside `defer`
  runs at exit time and reads variables then (Zig/Swift's rule, not Go's early argument evaluation).
- **Interleaves cleanly with last-use `@drop`.** Because `defer`s expand at every scope exit before last-use drop placement runs:
  - Any local referenced by a `defer` stays live until that `defer` runs and drops immediately *after* it (interleaving `defer(b) -> drop(b) ->
    defer(a) -> drop(a)` in strict LIFO order across nested scopes and early exits).
  - Any local *not* referenced by a `defer` (and not borrowed by one) drops eagerly at its last use before `defer` runs.
  - **Move-aware deferred explicit drops (`defer x.explicitDrop(...)`)**: when a `defer` statement is a direct single call to a
    `@drop(.explicit)` method on a local or `move` parameter (e.g. `defer a.deinit(inout alloc)` or `defer tx.rollback()`), it stays at scope
    exit in LIFO order and automatically disarms on paths where `x` was already moved (such as `return .ok(Pair.{ a, b })` or `tx.commit()`),
    using a drop flag when conditional — avoiding any need for a separate `errdefer` keyword. Compound `defer { ... }` blocks remain strict
    (never silently skipping side effects on move), and duplicate deferred drops for the same variable in one scope are rejected. `defer` may
    also initialize `out` parameters.
- **Per iteration.** A `defer` in a loop body runs at the end of each iteration (including `continue` and `break`): the body is the scope.
- **No escaping from it (`E336`).** `return`, `break`, and `continue` attempting to leave an enclosing `defer` are compile-time errors
  (`E336`); loops/labeled blocks and closures *inside* a `defer` may still use `break`, `continue`, and `return` locally.
- It is a statement: it has no value (`()`).

### Later

These are left out of v1 and can be added without changing anything above: `defer.err` (section 42; until then, `?? { |e| cleanup();
return .err(e) }`) and leaving a labeled closure (a labeled block and `break@name` cover it).

## 45. Source locations: `#loc`

`#loc` is the place where it is written, as a run-time value. In a default argument that place is the call site, since a default is filled in
at the call (Swift's `#file`, Odin's `#caller_location`). It is the one form: there is no separate caller-location keyword.

```text
panic :: fn(msg: str, at: Loc = #loc) -> never = builtin.panic(msg, loc = at)     // assert.dk

index :: fn(self, i: usize, at: Loc = #loc) -> in T {
    if i >= self.len { panic("index {i} out of bounds for {self.len}", at = at) }   // forwards the caller's place
    ...
}

xs[9]             // the report points here, not into `index`
here := #loc      // the place of this line
```

- **Forwarding is explicit.** A wrapper passes `at = at`, or it reports its own line (Odin's model). Rust's `#[track_caller]` forwards
  implicitly, so a signature doesn't show which functions do it; here the parameter is the signature. A caller can also pass a place it saved
  (`panic("bad", at = savedLoc)`).
- **`Span` and `Loc`.** `Span` (`syntax.dk`) is the compiler's id for a source range, compile time only; `cond.span()` gives one. `Loc`
  (`loc.dk`) is the run-time value: an index into a table of places the compiler emits per module, 4 bytes, immortal, `Copy`. `Loc.of(span)`
  converts at compile time (`assert` tags its op with `Loc.of(cond.span())`); `at.file()`, `at.line()` and `at.col()` give the text for code
  that writes it itself, such as a logger.
- **In the IR** a `Loc` is an op's location: `builtin.panic(msg, loc = at)` is `cf.panic "..." ~t` with `~t = [whole = loc(...)]`, so the report
  draws the marked source and then the stack, from the VM and from native code alike (`panics.md`).
- **Allocation places.** `Allocator.allocFn` and `resizeFn` take `at: Loc`, and `alloc` and `resize` default it to their caller's place, so a
  tracking allocator can name where each block came from in its leak report. The heap and arenas ignore it (the VM records every block's stack
  itself). It costs one 4-byte argument per allocation call. A function that allocates for its caller forwards it: `Any.box(x, at = at)`.

### Captures: `expr#name`

A capture names the place of a part of an expression, as a part of the IR's capture table (`~t = [whole = ..., part = ...]`, `panics.md`):

```text
total := price#p * count#c
if total > budget {
    panic("over budget", labels = [.{ at = p, text = "price is {price}" }, .{ at = c, text = "count is {count}" }])
}
```
```text
error: over budget
  ┌─ shop.dk:14:10
14 │ total := price * count
   │          ^^^^^   ^^^^^ count is 40
   │          price is 25
```

- **The form.** `#name` glued to the end of an operand evaluates the operand unchanged and binds `name: Loc` to its span. `#` is never an
  operator, so nothing is decided by whitespace: after an operand, `#` and a name is a capture; `#if`, `#for`, `#match`, `#run`, `#loc` and
  `#code`, `#insert`, `#[`, `#"` keep their meanings, and a construct's name can't be a capture's (`a#if` is an error at the token).
- **The range is the operand before it:** `a#la` is one name, `f(3, 4)#call` the call, `(b * f(3, 4))#prod` the product, `(a + b * c)#all` the
  whole expression; parentheses choose it. The statement's own place is `#loc`.
- **The name** is a `Loc` constant, bound in the enclosing block from the capture on, like a `:=`. It costs nothing at run time: it is an index
  into the module's table of places, the same in every iteration of a loop. It can be stored and reported later (an error value that carries
  `at: Loc`, reported where it is handled).
- **Reports.** `panic(msg, at = #loc, labels = [...])` takes `Label`s (`loc.dk`: `{at: Loc, text: str}`) and lowers to one op,
  `cf.panic "..." label p "..." label c "..." ~t`, so the report draws the line once with every part marked. A label's text with run-time values
  (`"price is {price}"`) needs interpolation to reach the IR's format arguments, as `assert`'s message does (section 2, "Strings").
- **With `assert`.** `assert` takes `labels` as `panic` does: `assert(price#p * count#c <= budget, "over budget", labels = [.{ at = p, text =
  "the price" }])`. A capture written inside an argument binds at the call site (it is a place in the caller's source, known when it is
  parsed), so a later argument of the same call can name it, even when the argument is a `Code` that is not evaluated. Beyond that, a function
  with a `Code` parameter can find the parts itself: `assert(xs[i] < limit)` could split the comparison, capture
  both sides and label each with its value (a "power assert"), once `Code` can be walked (section 40).
- **Captures pay off** when one statement has several places worth naming, or when a place must outlive the statement. For one place, `#loc`
  in a default argument already gives the caller's line.
- **Later: `#loc(param)`,** the automatic capture of an argument: the place of what the caller wrote for a parameter
  (`index :: fn(self, i: usize, at: Loc = #loc, iAt: Loc = #loc(i))`, so `xs[k + 1]` gives `iAt` = `k + 1`), for library functions whose callers
  shouldn't have to mark anything. It is the same part of the caller's capture table.

## 46. Printing: `Display` and the format spec

Status: decided 2026-11-29; the stdlib file is `fmt.dk`.

A value is printed by one trait, through one `Writer`:

```text
Display :: trait { show :: fn(self, w: inout Dyn(Writer), f: Format) { showFields(self, inout w, f) } }   // `{x}`, `{x=}`
```

- **Every value prints.** The provided `show` walks the type record (section 25), unrolled per type at compile time, so every struct, enum,
  tuple and array prints as `Point { x: 1, y: 2 }` with no annotation; a pointer prints its address and is not followed. A type writes its own
  `show` to override it. There is no separate `Debug` trait and no `?` in a format spec.
- **The compiler's opaque types print through their bindings.** `Code`, `Span`, `Ident`, `Token`, the metaprogramming types (`Decl`, `Package`,
  the event payloads, nodes; `frontend-meta.md`) and the build program's (`Workspace`, `BuildResult`, ...) declare `show` as
  `@compiler` functions, so `{d}` is a declaration's name; `{c}` is a
  piece of code as written; `{span}` is `file:line:col`. A `type` value prints its name (`{T}` is `Vec(i32)`).
- **Leaves** are bound in `fmt.dk`: integers, floats, `bool`, `str` and `String` (quoted and escaped when nested in another value or printed with `{x=}`), `Option(T)`, `Result(T, E)`, slices.
- An `Error` (section 42) shows its `message`: `{e}` is the message.
- At compile time the same functions run on the VM; what compile-time code prints goes to the build log, and `error(...)` messages are
  interpolated strings like any other.

### The format spec

```text
{x}           the value                   {x:#}        one field per line
{x=}          `x = ` then the value       {x=:.2}      `x = ` then the value with the spec
{n:x} {n:X}   hex                         {n:#x}       hex with 0x        {n:b} {n:o}  binary, octal
{f:.3}        3 digits after the point    {f:e}        exponent           {n:,}        thousands separators
{s:>10}       right in 10                 {s:<10} {s:^10}  left, centre   {s:*^10}     centre, filled with `*`
{n:+}         always a sign               {n:08}       zero-padded to 8   {x:>{w}.{p}} width and precision from values
```

The spec is `[fill][align][sign][#][0][width][,][.precision][type]`, with `type` one of `x X b o e E`, or none. It is
read at compile time into a `Format`, whose shape fields are compile-time (`$`), so a `show` is specialized for its spec and costs what
hand-written code would; only a width or precision from `{...}` is a run-time value. A spec a type can't use is an error at the string
(`{s:x}` on a `str`).

### How it reaches the IR

An interpolated string is a `Text` until it lands: the literal pieces and a writer of each value with its `Format`. Where a `Text` is
expected it is written straight to the destination; where a `String` is expected, `FromInterpolation` makes one through the context; where
the IR takes a format string (`panic`, `cf.assert`) the values go into its placeholders. Nothing is formatted twice, and nothing allocates
unless the destination is a `String`.

## 47. Key paths (`\Root.member`, `\.member`)

A **key path** is a typed, compile-time-verified path to a field, nested field chain, tuple element, method, or enum variant — avoiding error-prone string names in reflection, layout queries, `Dyn` witnesses, and higher-order functions, while avoiding heap allocation and multi-class keypath hierarchies.

```text
kp   := \Point.x                  // KeyPath(Point, f32)
city := \User.address.city        // KeyPath(User, str)
fst  := \(i32, str).0             // KeyPath((i32, str), i32)
id   := \Point.self               // KeyPath(Point, Point)
some := \Option(i32).some         // CasePath(Option(i32), i32)

// Module-qualified and generic roots resolve left-to-right (modules -> types -> members):
line := \core.syntax.Span.line    // KeyPath(Span, NonZero(u32))

// Root inferred from expected KeyPath(Root, _), MemberPath(Root, _), CasePath(Root, _), or fn(in Root) -> _:
names := users.map(\.name)        // literal coercion to fn(in User) -> str
names2 := users.map(kp)           // stored/composed KeyPath variables coerce too (not literal-only)
yOff  := offsetOf(\Point.y)       // guaranteed usize byte offset (folded at compile time)
wFn   := w.method(\.write)        // MemberPath(Writer, ...): exact erased method thunk
```

### Three typed path kinds (one syntax, zero heap allocation)

- **`KeyPath($Root: type, $Value: type)`** (`core.keypath`): points to a data field (or chain of fields / tuple elements) of type `Value` inside `Root`.
  - **Runtime representation**: `Copy`, `@repr(transparent)` over a single `@private` `usize` byte offset (8 bytes on 64-bit, zero heap allocation, trivially `Eq`/`Hash`/thread-safe). Only the compiler can construct a `KeyPath(Root, Value)` for real, visible fields of `Root`, so reading and writing through one is safe.
  - **One type, mode-controlled mutability**: There is no `WritableKeyPath` / `ReferenceWritableKeyPath` hierarchy — the receiver's mode (`in` vs `inout`, section 26) decides whether indexing reads or writes, matching `Slice(T)`:
    ```text
    x := p[kp]       // reads `p`'s field (`in Root` -> `Value`)
    p[kp] = 42       // writes `p`'s field (`inout Root`)
    ```
  - **Composition**: `kp1.then(kp2)` (`KeyPath(A, B)` + `KeyPath(B, C)` -> `KeyPath(A, C)`) adds the two byte offsets.
  - **Function coercion**: Where `fn(in Root) -> Value` (or `-> in Value`) is expected, **both** key-path literals (`users.map(\.name)`) and stored/composed `KeyPath` variables (`users.map(kp)`) convert directly to a field-projection function.
  - **Compile-time metadata (`$kp`)**: When passed to a `$kp` parameter, the path stays a compile-time value (0 runtime bytes) supporting `kp.offset()` (guaranteed `usize`), `kp.name()` (`str`), `kp.path()` (`str`), and `kp.info()` (`Member`), plus `offsetOf(\Point.y)`.
  - **`@repr(packed)` guard**: A compile-time `$kp` works on bit-packed fields (lowering to direct bit extract/insert); taking a run-time byte-offset `KeyPath` to a non-byte-aligned `@repr(packed)` field is a compile-time error suggesting `$kp`.
- **`MemberPath($Root: type, $Sig: type)`** (`core.keypath`, `struct.comptime`): points to a method or trait member (`\Writer.write`, `\.write`). Pure compile-time handle so methods cannot be passed to `offsetOf(...)` or `x[kp]`, while using the identical `\Root.member` / `\.member` syntax.
- **`CasePath($Root: type, $Payload: type)`** (`core.keypath`): points to an enum variant (`\Option(i32).some`, `\Result(i32, str).ok`, `\.some`), providing `extract(root) -> Option(Payload)` and `embed(payload) -> Root` (for payload-less variants, `Payload = ()`).
- **Visibility**: Key paths obey `@private` visibility on every step of the chain, so they never bypass encapsulation.
- **Lowering**: A compile-time `KeyPath` folds to a `usize` constant (sum of physical field offsets from layout). `x[kp]` lowers to a direct `struct.extract` / field write when `kp` is statically known, or a byte-offset `GEP` load/store on `x`'s slot when `kp` is a run-time value.

## 48. Algebraic rewrites, lattice facts, and cost models (`rewrite`, `@fact`, `@cost`)

Dark provides a unified high-level optimization surface built on three constructs that lower directly to DIL's `rewrite` dialect and Stage 1 e-graph pass (`hl-egraph`):

```text
@fact Sorted :: fn(xs: i64) -> bool

@cost(work = .nLogN)  sortVec      :: fn(xs: i64) -> i64 { ... }
@cost(work = .linear) filterVec    :: fn(xs: i64, p: i64) -> i64 { ... }
@cost(work = .linear) contains     :: fn(xs: i64, k: i64) -> i64 { ... }
@cost(work = .logN)   binarySearch :: fn(xs: i64, k: i64) -> i64 { ... }

seqLaws :: rewrite(xs: i64, p: i64, k: i64, f: i64) {
    // Involution + bidirectional commutation (method syntax supported)
    xs.rev().rev() => xs
    xs.rev().map(f) <=> xs.map(f).rev()

    // Lattice fact propagation & algorithmic upgrade
    Sorted(sortVec(xs)) => true
    Sorted(filterVec(xs, p)) => Sorted(xs)
    sortVec(xs) => xs if Sorted(xs)
    contains(xs, k) => binarySearch(xs, k) if Sorted(xs)

    // Linear buffer donation (only when `xs` has a single use)
    collectBuf(mapBuf(xs, f)) => mapInPlace(xs, f) if Unique(xs)

    // Multi-pattern join (DAG-aware @cost(cycles = ...) fusion)
    a := sin(x), b := cos(x) => {
        p := sincos(x)
        a => p.0
        b => p.1
    }

    // Interval guard integrated with `T within lo..=hi`
    myAbs(x) => x if Range(x).lo >= 0
}
```

- **`rewrite(params) [where ...] { clauses... }`** (or named `name :: rewrite(...) { ... }`, or single-clause `rewrite(...) => lhs => rhs`):
  - Clauses support directed (`=>`), bidirectional (`<=>`), pre-arrow (`lhs if guard => rhs`) or post-arrow (`lhs => rhs if guard`) guards, `@fact` propagation (`Fact(expr) => true | Fact(arg)`), multi-pattern joins (`a := e1, b := e2 => { p := shared; a => p.0; b => p.1 }`), generic / `extend` specialization, and nested placeholder composition `g(f(_))` on the RHS (e.g. `Vec(T).fromIter(xs.intoIter().map(f).map(g)) => xs.mapInPlace(g(f(_))) if Unique(xs)`).
  - RHS target functions not called directly in user code (e.g., `binarySearch`, `mapInPlace`, `compose`, `sincos`) are automatically demand-lowered when the corresponding LHS callees are live, and cleaned up by `symbol-dce` if unused.
  - Built-in stdlib rule sets include `iterLaws` (`std.core.iter`), `algoLaws` (`std.core.algo`, e.g. `Sorted` → `binarySearch`), and `vecBufferDonation` / `dequeBufferDonation` (`std.collections.{vec,deque}` zero-allocation `Unique(xs)` in-place fusion).
- **`@fact` / `@fact(join = .or | .and | .agree | .intersect)`**: declares a bodyless compile-time lattice predicate propagated across e-classes during saturation. Built-in facts are `Pure(x)`, `Unique(x)`, `Const(x)`, and `Range(x).lo` / `Range(x).hi`.
- **`@cost(alloc = N, work = .const | .logN | .linear | .nLogN | .quad, cycles = N)`** *(optional)*: sets a function's lexicographic `(alloc, work, cycles)` cost tuple for Stage 1 `hl-egraph` DAG extraction (stripped cleanly before MLIR/LLVM lowering). When `@cost(...)` is present, its values are used directly with zero body analysis; only rewrite-referenced functions that omit `@cost` (and their unannotated callees) have `alloc`, `work`, and `cycles` inferred from their lowered IR bodies.


## 49. Stackless Coroutines & Zero-Color Async

Dark provides **stackless coroutines** (`yield` / `Coroutine(Y)`) and a **zero-color async runtime** (`std.async`) that work identically across the DIL VM (`--no-jit`), ORC JIT (`--jit-eager`), AOT native (`-O3`), POSIX (`kqueue`/`epoll`/`poll`), Windows (`WSAPoll`), and `wasm32-unknown-wasi` (`poll_oneoff`).

### Generators (`yield` and `-> Coroutine(Y)`)

A function returning `Coroutine(Y)` suspends on each `yield expr` and compiles via DIL's `CoroSplitPass` into an inline, heap-free state machine:

```dark
countUp :: fn(limit: i64) -> Coroutine(i64) {
    i: i64 = 0
    while i < limit {
        yield i
        i += 1
    }
}
```

- `Coroutine(Y)` is `~Move` (pinned in place) and implements `Iterator`, working directly with `for x in countUp(5)`, `IterRef` adapters (`map`, `filter`, `enumerate`, `take`, etc.), and consumers (`sum`, `fold`, `collect`).
- Suspension status (`SuspendKind`: `Never`, `Direct`, `Transitive`) is cached in `dilm`/`FuncFlags` so non-suspending callees run with zero coroutine overhead on the normal sync stack.

### Zero-Color Async (`std.async`)

Ordinary synchronous-looking functions suspend automatically when invoked inside `async.run` / `async.runMulti` / `async.runShards` and run directly on the OS thread when called outside an async runtime:

- **Single-threaded & sharded reactors**: `async.run`, `async.scope`, `async.detach`, `async.yieldNow`, `async.sleep`, `async.timeout`, `async.runMulti` (multi-threaded hybrid lock-free pool), and `async.runShards` (thread-per-core sharded executors with linear multi-core scaling). Active per-thread runtime/worker state lives in typed `@threadLocal` slots accessed through `@inline(.never)` barriers (never inside `Context`), preventing stale cross-thread runtime pointers and LLVM TLS hoisting across `coro.suspend`.
- **Fair scheduling**: 61-step periodic non-blocking reactor/timer/remote poll (wait-free `MpscQueue` remote wakeup inbox), 128-op cooperative budget (`consumeBudget`, hooked into `std.net`, `std.fs`, and `std.sync.channel`), and a bounded LIFO handoff slot (max streak 8).
- **Hybrid lock-free offload**: `async.spawnBlocking`, reusable `async.Pool` (`Send + Sync`, combining a shared lock-free `MpmcQueue` injector with per-worker `WorkStealDeque`s, work-stealing, and deadlock-free nested help-draining), copyable `Send + Sync` `async.PoolHandle` (`pool.handle()`), and `async.currentPool()` for external OS threads (`std.thread.spawn`) and FFI callbacks.
- **Unified synchronization**: `std.sync` (`Mutex`, `RwLock`, `Condvar`, `OnceLock`, `Barrier`, `Semaphore`, `SignalTree`, `channel`) shares a single address-keyed park/wake layer (`std.sync.futex`) that parks the coroutine inside `std.async` and uses OS futex (`ulock`/`futex`/`WaitOnAddress`) outside it, plus raw OS-only `futex.{ waitOs, wakeOneOs, wakeAllOs }` for worker loops.
- **OS-native I/O readiness**: `kqueue` (macOS/BSD), `epoll`/`poll` (Linux), `WSAPoll` (Windows), and `poll_oneoff` (WASI Preview 1), hooked seamlessly into `std.net`, `std.http`, `std.fs`, and `std.process`.

## 50. Compile-Time Block Builders (`FromBlock`) & Trailing Blocks

Types implementing `std.core.literal.FromBlock` (`@compiler(Literal.block)`) transform plain `{ ... }` block literals at compile time (similar to Swift result builders):

```dark
extend ViewBuilder: FromBlock {
    fromBlock :: fn(block: Code) -> Code = rewriteBuilderBlock(block)
}
```

- When a `{ ... }` block appears where the expected type implements `FromBlock`, the checker evaluates `T.fromBlock(Code(block)) -> Code` at compile time and hygienically checks the returned `#code { ... }` expansion in place.
- `Code.statements()` and `Code.form()` classify statements into `.decl`, `.ifElse`, `.forIn`, `.whileLoop`, `.matchOn`, `.call`, `.binary`, `.expr`, and `.other`.
- **Swift-style trailing block/closure binding**: when a call ends with a trailing `{ ... }` block or closure and the callee's last parameter is not given by name, the trailing block binds directly to the last parameter even when earlier arguments are named or omitted via defaults (e.g. `VStack(spacing = 1) { ... }`, `Panel(title = "Services", accent = .green) { ... }`).
- See [`examples/tui`](../../../../examples/tui/README.md) for a complete SwiftUI-like declarative TUI layout example.

## 51. Systems & Data Standard Library Modules

- **`std.sync` & `std.sync.channel`**: `Atomic`, `Mutex`, `RwLock`, `Condvar`, `OnceLock`, `Barrier`, `Semaphore`, bounded/unbounded MPMC channels, `@align(.cacheline)` / `@align(.page)` / `@align(N)` padding, and `Send`/`Sync` auto-traits (including closure capture verification and view-borrow exclusivity).
- **`std.thread`**: OS threads (`spawn`, `JoinHandle`, `current`, `sleep`, `yieldNow`, `availableParallelism`) with `Send` bounds enforced on closures and return values.
- **`std.fs`, `std.process`, `std.env`**: Cross-platform filesystem I/O, child process spawning/piping (`posix_spawnp` + `poll` / `WNOHANG` + `spawnBlocking` + `waitWithOutput`), and environment inspection across POSIX, Windows, and WASI Preview 1.
- **`std.rand`**: `OsRng`, `SplitMix64`, `Xoshiro256PlusPlus`, Lemire unbiased integer ranges, and Fisher-Yates shuffle.
- **`std.net` & `std.http`**: `Ipv4Addr`, `Ipv6Addr`, `IpAddr`, `SocketAddr`, `TcpListener`, `TcpStream`, `UdpSocket`, and zero-color HTTP/1.1 client/server with keep-alive, chunked transfer encoding, and typed `Status` constants.
- **`std.json`**: Freestanding SIMD-accelerated (`NativeSimd(u8)`) JSON validator (`json.validate`), flat zero-copy SIMD Tape (`json.Document` / `DocView`), mutable DOM (`Value`, `JsonArray`, `JsonObject`, `parse`, `toJson`, `toJsonPretty`), and zero-boilerplate `AnyView` reflection serialization (`stringify`, `stringifyAny`, `writeAny`).
- **Recursive `[]Self` / `Vec(Self)` support**: cyclic `Type::MemRef { elem }` descriptors erase their DIL element type to `i8` while keeping `llvm.getelementptr[T]` element-scaled indexing and slicing, allowing arbitrary recursive structs and enums containing `[]Self` or `Vec(Self)` (ASTs, UI view trees, DOMs) while `Vec(T)` remains backed by `buf: []T`.

## 52. GPU Programming (`fn.gpu` and `std.gpu`)

Dark's GPU model prioritizes **seamless CPU ↔ GPU portability**: ordinary functions, slices, `for` loops, `for.parallel`, and multi-dimensional `Shaped + Index` (`IndexedIterator`) tensors run identically on CPU and automatically offload to GPU inside `gpu.run { ... }`, while `fn.gpu` and `gpu.launch` provide explicit kernel control when needed.

### Portable `fn` vs `fn.gpu`

- Ordinary `fn` functions are portable and may be called from both CPU code and GPU kernels (`gpu.launch`, `gpu.launchAsync`, `gpu.run`, `fn.gpu`).
- `fn.gpu` declares a GPU-only function that may invoke device intrinsics (`gpu.threadId`, `gpu.blockId`, `gpu.blockDim`, `gpu.gridDim`, `gpu.globalId`, `gpu.shared`, `gpu.barrier`, `gpu.allReduce`, `gpu.subgroupReduce`, `gpu.shuffle`, `gpu.mma`). Calling a `fn.gpu` function outside a GPU launch or another `fn.gpu` is a compile-time error (`E362`).

### Seamless Affine Offload (`gpu.run`)

```dark
gpu :: use std.gpu

// Same procedural helpers run on CPU or fuse into a single GPU kernel inside `gpu.run`:
gpu.run {
    scale(&xs, 3.0)
    addBias(&xs, 1.0)
}

// Idiomatic `Shaped + Index` 2D/3D tensors offload to 2D/3D `gpu.launch` for any runtime shape:
gpu.run {
    for inout v in tensor3 { v = v * 2.0 + 1.0 }
}
gpu.run {
    for c in tensor3.indices() { tensor3[...c] = tensor3[...c] + 1.0 }
}
```

- `gpu.run { ... }` (`@compiler(Gpu.run)`) tags the lowered closure with `schedule = "gpu"` and runs DIL's `gpu_schedule` pass pipeline:
  - Inlines direct callees (including `Index.index` and procedural helpers), fuses adjacent 1D loops on matching domains into a single `gpu.launch`, and attaches `buffers(%ptr[%bytes], ...)` automatically.
  - Offloads 1D, 2D, and 3D `affine.for` / `scf.for` / `scf.parallel` loop nests (with thread-private coordinate alloca privatization and safe zero-trip guards for empty shapes) to 1D/2D/3D `gpu.launch` grids.
  - Offloads 1D scalar reductions (`+`, `*`, `min`, `max`) via `gpu.all_reduce`, while keeping loops with loop-carried memory dependencies sequential.

### Explicit Kernels, Memory, `std.async`, and Device Discovery

- **Explicit launches**: `gpu.launch(blocks = ..., threads = ..., stream = ...) { ... }` and `gpu.launchAsync(...) -> gpu.Token` (accepting 1D `usize` or 3D `[3]usize` grid/block dimensions and Swift-style trailing kernel blocks).
- **Device memory**: `gpu.Buf($T)` (backed by `Option(Ptr(T))` with RAII `Drop`), `dev.upload` / `dev.download`, and zero-copy `buf.slice(start, count)` sub-views.
- **Streams & `std.async` integration**: `gpu.Stream.new()`, `tok.isReady()`, `gpu.waitOn(tok)`, and `gpu.waitAll(toks)` — inside `std.async.run`, `waitOn` cooperatively yields (`async.yieldNow()`) while `!tok.isReady()`, and blocks synchronously outside an async runtime.
- **Device discovery**: `gpu.available()`, `gpu.deviceCount()`, `gpu.device(i)`, `gpu.defaultDevice()`, and `dev.info()` returning `DeviceInfo` (`name`, `backend`, `kind`, `memoryBytes`, `computeUnits`, `maxThreadsPerBlock`, `subgroupSize`, `sharedMemoryBytes`, `hasF16`, `hasF64`, `hasTensorCores`, `unifiedMemory`) across Metal (`crates/gpu-metal`), CUDA/HIP (`crates/gpu-native`), WebGPU (`crates/webgpu`), and CPU fallback.
- See [`docs/gpu.md`](../../../../docs/gpu.md), [`crates/dil/src/doc/gpu.md`](gpu.md), and [`examples/gpu/`](../../../../examples/gpu/).
