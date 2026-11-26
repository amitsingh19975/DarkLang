# Front-end language: syntax and extension design (draft)

Status: design only, nothing here is built. First written 2026-11-23 from the design discussion, revised the same day
(one annotation syntax, explicit compiler bindings, table-based matching), and extended with the single-pass grammar,
the task scheduler and the parser machine (sections 16 to 18), then generics, traits, calls, operators and trust
(sections 19 to 27). This file is not wired into `mod.rs`: it describes the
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
"text"               a string
%x  @x               SSA name / symbol inside IR
@name(args)          an attribute or a value directive (section 3)
.x                   implicit member of the expected type (an enum variant or a static function)
```

`.x` is an implicit member expression, as in Swift. Given an expected type it resolves to a variant or static function
of that type. When the expected type is an enum with no variant or static function of that name, it looks through the variants that hold
one payload, at any depth, and requires exactly one match: where a `Kind` is expected, `.expr` is `.atom(.leaf(.expr))`.
Outside IR bodies `@name` starts an attribute or directive; inside an IR region `@name` is a symbol reference.

- `r#name` is a raw identifier: it names `name` even when `name` is a reserved member (`Type`, `Info`) or the first token of a form in scope (`if`,
  `match`, `step`). It is allowed wherever an identifier is (declarations, fields, variants, parameters, member access). `x.r#Info` is a
  user member called `Info`, and `x.Info` stays the record. The prefix is exactly `r#` followed by an identifier start, so it doesn't clash
  with `#if` after a name or with a raw string, `r#"..."`, if there ever is one. The name in type information has no `r#`.
- Naming (Swift's): types, including associated and nested ones, are PascalCase; fields, methods, functions and enum variants are camelCase
  (`.some`, `.wouldBlock`), so a variant never collides with the reserved `Type` and `Info` (a lint, section 30).
- `$` may continue an identifier (`a$b`) but never starts one, so `$T` is `$` then `T` (generic binders, section 19).
- Operators are maximal runs of operator characters, with a `.` allowed only in a run that starts with one; fixity comes
  from the whitespace around a token (section 22).
- A number followed by `.` and an identifier lexes as an integer, a dot and a name (`4.add(1)`); a fraction needs a
  digit after the dot.

## 3. Declarations and attributes

```text
name :: value                  constant, public by default
name := expr                   variable
name: Type = expr              typed variable
T :: A | B                     union type

@private @inline
f :: fn(x: i32) -> i32 { ... }

S :: struct(packed) { a: i3, b: i5 }
```

- An **attribute** is `@name(args)` written before what it annotates: a declaration, an enum variant, a struct field,
  a union member, or a type-constructor expression (`return @type_info(...) struct(transparent) { ... }`). Zero or more may precede
  it, on one line or stacked on lines above. The arguments are ordinary expressions; a compiler path is written
  unquoted: `@compiler(Parser.token)`.
- A **value directive** is the same `@name(args)` on the right side of `::`; it produces a compile-time value.
  `@fn.flavour` and `@intrinsics_api` are available in the compiler tree only; `@paste` (section 6) and `@operator`
  (section 22) are open to everyone.
- A **statement directive** is `@name(args)` standing alone as an item or statement, with no declaration after it and
  no value (`@paste(..., as: .code)`).
- A name is exactly one of the kinds; using it in the wrong position is an error.
- Each construct states which attributes it accepts. An unknown or inapplicable attribute is an error that lists the
  valid ones for that target.
- **Four markers, one job each.** Every construct is marked the same way:

  | Marker | Means | Examples |
  |---|---|---|
  | `X(...)` | representation: layout or storage | `struct(c)`, `struct(packed)`, `struct(transparent)`, `enum(u8)`, `enum(c, u8)` |
  | `X.name` | a variant of the construct (its grammar or lowering differs, and the checker enforces it), or a part valid only inside it | variants: `fn.syntax`, `fn.ir`, `fn.op`, `fn.trait`, `for.parallel`; a part: `for.reduce` |
  | `@attr` | a property or a hint: the grammar is unchanged | `@private`, `@inline`, `@shadow`, `@since(N)`, `@deprecated("...")`, `@compiler(path)`, `@copy`, `@pinned`, `@explicit`, `@unsafe`, `@deref`, `@drop`, `@unroll(N)`, `@type_info(...)` |
  | `#X`, `#( )`, `#{ }`, `#[ ]` | compile time: a construct, an evaluation, a quote, functions applied to a declaration | `#if`, `#match`, `#for`, `#ir`; `#(fib(30))`; `#{ x + 1 }`; `#[flags]` (section 40) |

  An `@attr` is read by the compiler and runs no user code; `#[f]` runs the compile-time function `f` on the declaration (section 40).
  The test between a variant and an attribute is whether it changes what you may write: `for.parallel` takes a `reduce` clause that `for`
  doesn't, `fn.ir` has an IR body; `@unroll(4)` and `@inline` change nothing that is written. A construct has at most one variant and any
  number of attributes (`@unroll(4) for.parallel i in 0..n { }`); two variants that would combine are a new variant with its own name. A *part* is a
  statement valid only inside a construct's body, so it hangs off that construct's keyword instead of taking a word of its own (`for.reduce` inside
  `for.parallel`): the language reserves only its construct keywords, and a variable may be called `reduce`. Words that continue a construct inline
  (`else`, `=>`, `in`) are its own grammar and stay plain. `#` is
  separate because compile-time evaluation applies to every construct the same way. One exception: `using #if` keeps the keyword `using` (the
  same word as `using` on a field), section 31.
  The marker attribute (section 4) is a placeholder. `@private` also covers plain constants (`@private limit :: 10`); `@private(file)` limits a name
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
struct { a: A }            struct<reorder, a: A>    the front end emits the IR layout word `reorder` by default; `struct(c)` emits `c`
union { ... }              union<...>
enum with payloads         union<variant structs, each starting with the tag>   tag = iN, the smallest width that fits (or `enum(u8)`)
enum(c) with payloads      struct<tag: iN, payload: union<...>>      the C shape, only when asked
enum with no payloads      iN
tuple, function type       tuple<...>, function type
struct(transparent)         exactly its single field's IR type
Foo<T> generic             type.def @Foo<T: type> = ...
marked (host) types        no IR type: an error in any IR signature
```

- Layout is declared, never guessed: a type's layout follows a fixed, documented rule, and `fn.ir` code that touches a
  type uses `layout.offset_of`. C layout is followed only when asked (`struct(c)`, `enum(c)`), as in other languages: C has no
  standard for enums with payloads, so the default enum layout is the compact one. The IR says the same: a plain `struct<...>`
  is the language's layout (fields by decreasing alignment), `struct<c, ...>` is C's, and `!llvm.struct` is C. A tuple is the struct of positional fields (`tuple<A, B>` is
  `struct<0: A, 1: B>`, `tuple<c, A, B>` is `struct<c, 0: A, 1: B>`), so it is laid out and optimized as any struct is. A variant of an enum is
  a `c` struct that starts with the tag, which the front end writes in the order it wants (so the tag stays first). A spare bit or a null in a payload is used
  for the tag automatically (below); `struct(c)` and `enum(c)` opt out.
- **Optional values.** The IR has no niche layout (no `Option`, no variant type): the front end builds an optional from what
  the IR has, and the user writes nothing for it. `?T` is as small as `T` when `T` has a free bit pattern, and the rule is one
  for every type: a type says which patterns it never holds (an integer by its range, section 24), so `?T` keeps `T`'s storage and
  uses the first free pattern for none. "Is some" is a compare with that pattern, making one is a `select`, and the payload of a
  none means nothing (two nones are equal whatever it holds).
  - Pointers (`*T` is non-null, so `?*T` is the pointer with null for none), a `bool`, an enum with unused tags, an integer whose
    width does not fill its storage (`u7`, `u31`) and a library `Range(T, lo, hi)` or `NonZero(T)` all have free patterns; `u32`,
    `i64` and the like have none, so `?u32` is a separate tag and 8 bytes.
  - **Choosing the sentinel.** A type with a range uses the first free pattern after `hi` (`Range(u32, 0, 100)` is none at 101). A type with no
    range, an integer whose width is not a power of two (`u7`, `u24`, `u31`), uses the largest pattern of its storage, all ones: `?u31` is none at
    `0xFFFFFFFF`. A full-width integer has no sentinel. Packing looks at the range first: a field of `Range(u32, 0, 100)` in a `packed` struct takes the 7 bits
    the range needs (stored as `x - lo`), and `?` of it is none at 101 in the same 7 bits, with no tag bit.
  - Nesting works: `niche_of(?T)` is `niche_of(T)` with its first pattern taken, so `??NonZero(u32)` is still 4 bytes.
  - It is the front end's decision per type, from the type information (`niche_of(T)`, a comptime query; a type generic over
    `?T` is decided when it is instantiated), and `struct(c)` or `enum(c)` opts out. The IR needs no word for it: a none is a
    plain integer or pointer value. (The IR cannot guess it from a plain `struct<i1, ptr>`, whose two fields are both live.)
- **Enum layout.** The default is compact: the tag is the first byte of every variant, so a variant is
  `struct<tag, its fields...>` and the enum is the union of them; the size is that of the largest variant, and reading
  the tag is a one-byte cast. `enum(u8)` names the tag's type (the smallest that fits by default). A variant with a
  payload of struct type (`int(IntInfo)`) is an ordinary payload field of that type, like `some(Point)`: nothing is
  spliced. `enum(c)` selects the C shape `struct<tag, payload: union<...>>`: the tag, then the union at its alignment;
  use it for interop and for tables that tools read (`TypeInfo`, section 25), where the member structs stay real,
  addressable types. The front end writes each variant struct with the IR layout word `c`, never `reorder`, which sorts
  by alignment and moves the tag off offset 0 (checked: the tag lands at 30). A `match` on a place binds by reference,
  because fields such as self-relative pointers are defined by their own address. `using` on a struct field has Jai's
  meaning everywhere: the field's names are promoted, the field stays nested, and a pointer converts to a pointer to its
  first `using` field.
- Parameter modes (`in`, `inout`, `out`, `move`, section 26) map to the IR ownership attributes (`borrow`, `mut`, `out`,
  `own`), so the ownership verifier runs on language functions and `fn.ir` alike.
- A language function is an IR `func.func`. Its symbol is its path (`std.array.with_capacity`); an overload gets a
  mangled suffix from its signature.

### The marker

An attribute on a type (name undecided, written *marked* here) for types that never exist at runtime. It means:

1. The type has no target layout: target `size_of`, runtime storage and FFI are errors. It does have a host layout in
   the VM, so comptime code constructs, matches and stores values normally.
2. A value of the type can't reach runtime code or an IR signature.
3. It propagates to containing types and to functions that take, return or build such values. Calling such a function
   from runtime code is an error.

The marked roots are `Leaf`, `Mode`, `Category`, `ShapeId`, `Kind` and the types built from them, `Flavour`, and the
compiler's opaque `Token`, `Ident`, `Node`, `Span`. The error names the chain: which type, through which field, reaches
which runtime function. It is orthogonal to the compiler binding (section 10): `Leaf` has both, `Array` only the binding.

## 5. Library base

All of it is stdlib code. The parts that touch memory live in the compiler tree and are written with `fn.ir`.

```text
builtin :: use @compiler(builtin)

UInt :: fn($N: u32, $Lanes: usize = 1) -> type { ... }          // section 24: struct(transparent) over `builtin.integer(N, Lanes)`
SInt :: fn($N: u32, $Lanes: usize = 1) -> type { ... }
u8 :: UInt(8)   u32 :: UInt(32)   i32 :: SInt(32)   usize :: UInt(...)

Ptr   :: fn($T: type) -> type { return struct(transparent) { raw: !llvm.ptr } }           // T is a phantom
Slice :: fn($T: type) -> type { return struct { ptr: Ptr(T), len: index } }               // a view
Array :: fn($T: type) -> type { return struct { ptr: Ptr(T), len: index, cap: index } }   // owning, growable
Bool  :: enum { false, true }
Optional :: fn($T: type) -> type { return enum { none, some(T) } }

opt_type   :: fn.syntax(?, t: .type) -> type { builtin.node.type_app(Optional, t) }
slice_type :: fn.syntax("[", "]", t: .type) -> type { builtin.node.type_app(Slice, t) }
```

- `uX` of any width is `UInt(X)`. Signedness lives in the language's operations, not in the IR type, so a `u8` is an
  `i8` in the IR.
- At compile time the allocator is the evaluated module's host arena, released as one unit when the module is done.
- The compiler knows no collection type. The generic library types the compiler must read (`Array`, `Optional`) carry
  compiler bindings in their definitions (section 10); the compiler knows their fields, never their behavior.

### Literals and sugar protocols

The compiler knows hook names, not types. A literal with an expected type calls that type's hook at compile time; the hooks
are `@explicit` traits (a type opts in, as in Swift), bound to the compiler with `@compiler(Literal.*)`:
```text
@compiler(Literal.int) @explicit
FromIntLiteral :: trait(T) { from_int :: fn(v: IntLit) -> T }                 // IntLit: an arbitrary-precision comptime value

extend SInt($N, $K): FromIntLiteral {
    from_int :: fn(v: IntLit) -> Self {
        check(v.fits_signed(N), "{v} does not fit in {name_of(Self)}")        // the error text is the library's
        return Self.splat(Self.Scalar.from_bits(v.to_bits(N)))
    }
}

@compiler(Literal.string) @explicit
FromStringLiteral :: trait(T) { from_string :: fn(bytes: []u8) -> T }         // the bytes are an immortal view of read-only data

@compiler(Literal.array) @explicit
FromArrayLiteral :: trait(T, Elem: type) { from_array :: fn(elems: move [$N]Elem) -> T }
extend [..]$T: FromArrayLiteral(T) { from_array :: fn(elems: move [$N]T) -> Self { ... } }

@compiler(Literal.none) @explicit
FromNoneLiteral :: trait(T) { from_none :: fn() -> T }
extend ?$T: FromNoneLiteral { from_none :: fn() -> Self { return none } }
```
- There are protocols for floats, booleans, characters, and later dictionaries and string interpolation. The hooks are pure
  comptime functions, so they fold to constants and cost nothing at run time; a hook's `check` message is the error.
- The expected type picks the hook (`x: u8 = 300` calls `u8`'s). With no context, a default literal type declared in the
  stdlib applies (`@compiler(Literal.default.int) IntLiteralType :: i32`, likewise float, string and array); the build script
  can change a default before the first file (frozen afterwards, like other grammar-affecting settings). A literal passed to
  a generic `$T` takes the default; two candidate types are an error asking for an annotation.
- Other sugar expands to library protocols the same way: `x[i]` to the `index` projection, `for x in c` to an iterator
  protocol (`iter` gives a view-type iterator whose `next` returns `?in T`), `a..b` to range operators, `"a {x}"` to an
  interpolation protocol, and the type sugar (`[]T`, `[..]T`, `?T`) to stdlib `fn.syntax` forms that can be replaced.

## 6. Imports and directives

```text
use geom                                       by name: its public names unqualified (a glob); no syntax
c :: use geom                                  by name, qualified: c.Vec2; no syntax
Vec2 :: use geom.Vec2                          one item, unqualified; no syntax
use.syntax app.ctl                             (placeholder spelling) activates a package's forms; binds no names
                                               a package on the trusted list (section 23) needs no import for its forms

@paste("conn.dark", as: .module)               by path: the file joins this module (own grammar, shared names)
@paste("parts/err.dark", as: .code)            splice the file's text here, parse in place
src  :: @paste("../enum.dk", as: .string)      the file's text as a comptime String
blob :: @paste("table.bin", as: .bytes)        the file's bytes as a Slice(u8)

api       :: @intrinsics_api(5)                the root file of the stdlib's compiler tree declares exactly one
fn.syntax :: @fn.flavour(...)                  compiler tree only: declares a declaration flavour (section 11)
```

- There are no implicit imports, no prelude, no global export. The grammar at a point in a file is exactly the imports
  and definitions above that point (section 16): a `use` or `@paste` can appear anywhere an item or statement can, and
  a form or name is visible only below it, never above it (no hoisting). This is the one exception to "declarations
  are order-independent": other declarations of a unit resolve in the stage graph (section 17).
- **Syntax is opt-in, for security.** A form runs code at parse time, so it can change what the code around it means.
  A plain `use` brings names only. A package's forms are active in a file only if the package is on the build
  script's trusted list (section 23; the stdlib is on it by default, and it can be removed), or the file writes an
  explicit syntax import (`use.syntax app.ctl`, placeholder spelling). An item import (`Vec2 :: use geom.Vec2`) never
  activates forms.
- Syntax activates a whole package's (or module's, see section 30) exported forms; there is no per-form selection (so a
  table cache key is a set of syntax imports). A conflict between two imports is an error unless one is `@shadow`.
- Everything an import brings is scoped to the file or block that wrote it. There is no re-export of any kind: an
  import is visible only inside its own file or block. A name is handed on with an ordinary public alias
  (`Array :: core.Array`); forms are never handed on, so each file imports the syntax it uses.
- A path in `use` starts with `self`, a package found under a root registered by the build script (`w.add_root`), or
  the stdlib. A package is a folder under a root, and its entry file has a fixed name by convention
  (`module.dk`, placeholder). A name found under two roots is an error; there is no silent search order. Name imports
  never block the parse; only the syntax imports do (section 16).
- `@paste` takes a constant path (relative to the file, never leaving the package) or a `Source` value, so generated
  text can be spliced (`@paste(gen.tables(), as: .code)`). It may call only builtins and functions of imported
  packages (the reach limit of form bodies). Modes:
  - `.module`: no value; the file is parsed as part of this module, lazily, and its names resolve in the stage graph.
  - `.code`: no value; the text is parsed in place under the current grammar and scoped like the surrounding code (a
    block-level paste pops at the block's end).
  - `.string`, `.bytes`: a comptime value; nothing is parsed; only the content hash joins the cache key.
- A mode that makes a value needs a left-hand name; a mode that doesn't must not have one. Both mismatches are errors
  that name the right form.
- A file has one role: `Member` (`.module` or `w.add_dir`) or `Pasted` (`.code`). A conflict is an error naming both
  sites, independent of thread timing. A file nothing references is never parsed (a lazy unit). A `.code` file is
  never parsed on its own, so it needs no marker; the language server parses an unreferenced file ad hoc as a
  single-file module. Include cycles through `.code` are errors (found with the include stack); a `.module` cycle is
  fine.
- A form's expansion is resolved where the form is defined, so users import only the names they write.
- New stdlib forms carry `@since(N)`, so a unit on an older edition doesn't see them.
- Visibility: public by default, `@private` limits a name to its package, `@private(file)` to its file.
- `@` names are a fixed set owned by the compiler. An unknown or restricted attribute or directive is an error that
  lists the known ones. `@compiler`, `@fn.flavour` and `@intrinsics_api` are accepted only in the compiler tree;
  `@paste` is open.

## 7. Functions and flavours

```text
f :: fn(a: i32, b: i32) -> i32 { return a + b }

g :: fn.ir(%ctx: !llvm.ptr, %cap: index, %x: $T) -> Array(T) {   // the existing IR text as the body
  %bytes = arith.muli %cap, %size : index
  %ptr   = func.call_indirect %alloc(%bytes) : (index) -> !llvm.ptr
  func.return %arr : Array
}

@compiler(Node.step)
step :: fn(n: Node) -> Node                                    // a builtin: no body, the attribute is the implementation
```

- `fn.ir` is open to everyone, like `unsafe`: the IR is a user-facing language here and the verifier and ownership
  passes run on it. In `fn.ir` the context is an explicit parameter (`%ctx`); a plain `fn` passes it implicitly and
  the lowering adds it. Generic binders (`$T`) are written in the parameter list like any function's (section 19).
- A language function is callable from IR (`func.call @with_capacity(%ctx, %cap)`) and an `fn.ir` function is callable
  from the language with a typed signature.
- A `fn` declaration may omit its body only if it has `@compiler`; otherwise it is an error. The builtins live in the
  compiler tree's `builtin` module (`builtin.node.step`, `builtin.parse.expr`, ...) as such declarations. A builtin
  may be named like a form's leading word (`for`): forms are active only where their module is imported, and the
  compiler tree files import only what they need.
- Flavours are declared in the compiler tree (section 11). The plain function is the family root,
  `fn :: @fn.flavour(...)`; `fn.syntax`, `fn.ir` and `fn.op` are members of it, and a flavour is a path
  (`fn.op.prefix`, `fn.op.postfix` are sub-flavours of `fn.op`).

## 8. Inline IR

```text
total := #ir(%p = &count) -> index {      // explicit bindings: addresses, expressions
    %r = arith.muli %len, %k : index      // len and k captured automatically: by value, read-only
    yield %r : index                      // the single exit (placeholder name)
}
```

- `#ir` is an ordinary stdlib form, not a compiler directive:
  ```text
  @private Bind  :: fn.syntax(ssa: .ssa, =, v: .expr) { builtin.node.ir_bind(ssa, v) }
  @private Ret   :: fn.syntax(->, t: .type) { t }
  @private Binds :: fn.syntax("(", bs: .many(Bind, ","), ")") { bs }
  ir_snippet :: fn.syntax(#, ir, binds: .opt(Binds), r: .opt(Ret), body: .ir_region) -> expr {
      builtin.node.ir_snippet(binds, r, body)
  }
  ```
- **Capture.** A `%x` use with no definition in the snippet or in the explicit bindings is looked up among the visible
  language locals, parameters and module constants, and copied at entry. Functions and globals are `@name` symbols.
  Mutation, renames and expressions need an explicit binding, `%p = &x`. Host values can't be captured.
- **No shadowing.** Snippet definitions (results, block arguments), explicit bindings and visible variables share one
  flat namespace, and a clash is an error. It applies whether or not the variable is captured. The only allowed
  same-name binding is `%len = len`.
- **One entry and one exit.** A snippet may have several blocks but can't branch out and can't `func.return`.
- **Result type.** `-> T` is optional when the context gives one (an annotated variable, a return position, a known
  parameter or field type). With no expected type, or several overload candidates, it is required. The `yield` type
  must equal the IR type that `T` maps to; because of `struct(transparent)`, the context's language type decides the meaning.
- **Verification.** The snippet is inlined into the enclosing function and the normal checks (types, dominance,
  ownership) run on the whole function. Diagnostics point at the exact line inside the snippet.
- **Symbols.** `@name` inside the IR region resolves through the language's scope and explicit imports to the mangled
  symbol.
- It is allowed in runtime and comptime code, and not in a `fn.syntax` body under the v1 body restriction.

## 9. `fn.syntax`

```text
@attr...
Name :: fn.syntax( item, item, ... ) [-> Category] { call-only body }

item  := ident ":" Kind          capture (an ident without a kind is an error)
       | "tok" [":" Kind]        exact token when the kind is omitted (default .token)
       | .glued                  no whitespace between the previous token and the next
Kind  := .leaf | SyntaxName | "tok" | .one_of(k, ...) | .opt(k) | .many(k, sep) | .some(k, sep)
Leaf  := token iden literal string expr stmt block binder pat type item call_block ssa ir_region
Category := stmt expr item type pat
```

- `-> Category` makes an entry form: it is the surface of a statement, expression, item, type or pattern, and it must
  start with a literal token. No `->` makes a sub-pattern, usable only as a kind. Operators are not supported yet.
- The kind position is an ordinary compile-time expression of type `Kind`. Naming an earlier `Syntax` constant means
  that sub-pattern. A form can't name itself or a later one in v1 (section 16): recursion goes through builtin kinds.
- `.glued` between two items means no whitespace between the previous token and the next one: `"#", .glued, "if"` matches `#if` and not
  `# if`. It sets `glued` on the item after it, and is not an item itself. Whitespace is otherwise ignored. It is a check on the next token's
  "space before" flag (the one section 22 reads for fixity), after that token matches, so it adds no step to the matcher. It is allowed in item
  position only. Two forms that differ only in this constraint have equal specificity, which is an error that names both.
- In an item position, a word or an operator with no `: kind` after it is an exact token, and keeps the kind the lexer gave it (a keyword-like
  word, an operator), which is what highlighting and hover show: `fn.syntax(else, if, c: .expr, body: .block)`, `fn.syntax(->, t: .type)`.
  A token that would be read as part of the list itself is written as a string, which must lex as exactly one token: `,` `:` `.` and the
  brackets `( ) [ ] { }` (`"("`, `"{"`). In a kind position (inside `.one_of`, `.opt`, `.many`) a bare name is an expression, so a token there is
  always a string: `.one_of("while", "until")`. A char literal (`'x'`) is never a token.
- A token item may be named: `how: .one_of("while", "until")` captures which token matched.
- Captures reach the body as named parameters, in order, typed by their kind. Literal tokens carry no value and are
  not parameters.

| kind | capture type |
|---|---|
| `.iden` / `.token` / `"tok"` | `Ident` / `Token` / `Token` |
| `.literal`, `.string` | the literal value |
| other leaves, a sub-pattern | `Node` / that pattern's result |
| `.opt(k)` | `?T` |
| `.many(k, sep)`, `.some(k, sep)` | `Array(T)`, non-empty for `.some` |
| `.one_of(a, b)` | a union of the members' types |

- The v1 body of a `fn.syntax` is `builtin` calls, calls to other forms, literals and capture names. Anything that
  calls another function is a general comptime body (section 13, tiers 2 and 3). A v1 body must be pure.
- Overload sets are formed by the matcher from shared leading literals and resolved by specificity (literal token,
  then `.iden` or `.literal`, then `.expr`). Equal specificity on the same input is an error that names both forms.
  Calling a form from another form (`for_in(x, it, body)`) resolves by argument kinds, with literals skipped.

## 10. The syntax data model, and compiler bindings

Compiler tree, language code. Flat: no pointers and no self-containing type. Nested repetition is not expressible,
because `Rep.of` is `RepOf` (an `Atom` or an `Alt`), and `Alt.of` is `Array(Atom)`.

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
    @compiler(Parser.item_decl)  item,        @compiler(Parser.call_block) call_block,
    @compiler(Parser.ssa)        ssa,         @compiler(Parser.ir_region)  ir_region,
}
ShapeId :: struct(transparent) { @compiler(Shape.raw) raw: u32 }          // a declared sub-pattern, by name

Atom :: enum {
    @compiler(Kind.Atom.leaf) leaf(Leaf),   @compiler(Kind.Atom.shape) shape(ShapeId),   @compiler(Kind.Atom.token) exact(Token),
}
Alt  :: struct { @compiler(Kind.Alt.of) of: Array(Atom) }                 // .one_of(...)
RepOf :: enum { @compiler(Kind.RepOf.atom) atom(Atom),   @compiler(Kind.RepOf.alt) alt(Alt) }
Rep  :: struct {                                                          // .opt / .many / .some
    @compiler(Kind.Rep.of)   of: RepOf,
    @compiler(Kind.Rep.mode) mode: Mode,
    @compiler(Kind.Rep.sep)  sep: ?Token,
}
Kind :: enum { @compiler(Kind.atom) atom(Atom),   @compiler(Kind.alt) alt(Alt),   @compiler(Kind.rep) rep(Rep) }

Name :: enum { @compiler(Name.ident) ident(Ident),   @compiler(Name.token) token(Token) }
Item :: struct { @compiler(Item.name) name: Name, @compiler(Item.kind) kind: Kind = .token, @compiler(Item.glued) glued: bool = false }
Glue :: enum { @compiler(Glue.glued) glued }                               // `.glued` in an item list, see section 9

Signature :: struct { @compiler(Signature.items) items: Array(Item), @compiler(Signature.result) result: ?Category }
Syntax :: fn($R: type) -> type {                                          // entry forms are Syntax(Node)
    return struct { @compiler(Syntax.sig) sig: Signature, @compiler(Syntax.build) build: Builder }
}
Flavour :: struct { ... }                                                 // attrs, items, result, body (section 11)
```

(The registry paths above are placeholders; the shape of the declarations is the point.)

- A public `Syntax` constant with a result category registers when its module is imported. A comptime script can also
  build and register `Syntax` values; the registering module is fully evaluated before any importer is parsed.
- `build` receives the captures and returns a `Node` (a sub-pattern may return any marked value, which is why `Syntax`
  is generic in its result).
- `fn.syntax` is sugar for a `Syntax` value:
  ```text
  for_in :: Syntax(Node){
      sig = { result = .stmt, items = [
          { name = "for" },
          { name = x,    kind = .binder },
          { name = "in" },
          { name = it,   kind = .expr },
          { name = s,    kind = .opt(Step) },
          { name = body, kind = .block } ] },
      build = fn(x: Node, it: Node, s: ?Node, body: Node) -> Node { builtin.node.for(x, it, body, step: s) },
  }
  ```
- Helper constructors (`Alt.one_of`, `Rep.opt`, `Rep.many`, `Rep.some`) are static functions found by the leading dot.
  Sub-pattern atoms are `ShapeId`s: naming a `Syntax` constant where an `Atom` is expected converts to its id.

### Compiler bindings (`@compiler`)

An `@compiler(Owner.member)` attribute binds a language member to a compiler entity, by an explicit path, and never by
name or position. It is accepted only in the compiler tree.

- It can go on an enum variant, a struct field, a union member, and a bodiless `fn` (a builtin).
- **All or nothing.** If any member of a type has a path, every member must, and all paths of one type share one owner
  (the part before the last component), which is how the compiler type is identified.
- **Named unions.** A union type that crosses the boundary must be a named type with a path on each member. An
  anonymous union in a bound field is an error (hence `RepOf`).
- **Order and layout are free.** Discriminants and offsets are whatever the language declares; the compiler converts
  through a per-type translation table built when the stdlib loads (language offsets come from the IR's `layout`
  queries), cached by hash. `.dilm` stores language values, so a compiler refactor that reorders its internal enums does
  not invalidate cached data.
- **Cold path only.** Conversion happens when a `Syntax` value is registered, never while matching. Opaque ids
  (`Node`, `Token`, `Ident`, `Span`) cross as plain integers.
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
@private KindAnn   :: fn.syntax(":", k: .expr) { builtin.syntax.kind_of(k) }    // k is evaluated at comptime as a Kind
@private ItemPat   :: fn.syntax(name: .one_of(.iden, .token), ann: .opt(KindAnn)) { builtin.syntax.item(name, ann) }
@private ResultAnn :: fn.syntax(->, c: .iden) { variant_named(Category, c) }

fn.syntax :: @fn.flavour(
    attrs:  allow(private, inline, shadow, since(int), deprecated(string)),   // placeholder spelling
    items:  .many(ItemPat, ","),
    result: .opt(ResultAnn),
    body:   .call_block,
)

@private IrParam :: fn.syntax(name: .ssa, ":", t: .type) { builtin.syntax.ir_param(name, t) }

fn.ir :: @fn.flavour(
    attrs:  allow(private, inline, since(int), deprecated(string)),
    items:  .many(IrParam, ","),
    result: .opt(ResultAnn),
    body:   .ir_region,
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
@private Step :: fn.syntax(step, n: .one_of(.iden, .literal)) { builtin.node.step(n) }

for_in :: fn.syntax(for, x: .binder, in, it: .expr, s: .opt(Step), body: .block) -> stmt {
    builtin.node.for(x, it, body, step: s)
}

unless :: fn.syntax(unless, c: .expr, body: .block) -> stmt {
    builtin.node.if(builtin.node.not(c), body)
}

@private Arm :: fn.syntax(p: .pat, =>, e: .expr) { builtin.node.arm(p, e) }
match_ :: fn.syntax(match, s: .expr, "{", arms: .many(Arm, ","), "}") -> expr { builtin.node.match(s, arms) }

loop_kw :: fn.syntax(loop, how: .one_of("while", "until"), c: .expr, body: .block) -> stmt { ... }  // how = the matched Token
```

A user file and the optional build program:

```text
use std.core
use std.io

foreach :: fn.syntax(foreach, it: .expr, as, x: .binder, body: .block) -> stmt { for_in(x, it, body) }

main :: fn() {
    total := 0
    for i in range(0, 10) step 2 { total += i }
    foreach items as x { print(x) }
    unless total > 100 { print("small") }
}

// build.dark
build :: fn(w: Workspace) {
    std.build.default(w)
    w.set_opt(.speed)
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
   from the registry and are guarded by `@intrinsics_api`.
2. **VM.** Any other body is an ordinary comptime function called through the mapped `Capture` data, and runs on the VM.
3. **JIT.** The existing counter-based promotion tiers a hot body up in the background and swaps the function pointer
   in, as for other tiered functions. Nothing is special for syntax.

- Bodies must be pure over their captures (no I/O; only the node-building API), enforced by the effect check. That keeps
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

- The stdlib package is selected by the driver or the build program; opting out means supplying another stdlib package.
  Its `compiler` module tree is the only place `builtin` exists and the only place `@compiler`, `@fn.flavour` and
  `@intrinsics_api` are accepted. A user module named `compiler.dark` is an ordinary module: identity is the stdlib
  package's canonical path, never a file name or a search order.
- `builtin` is the namespace of the bodiless `@compiler` functions (parsers, node constructors, syntax helpers, the
  number-type builders, `check`, registration). A file of that tree names it explicitly with
  `builtin :: use @compiler(builtin)`; it appears only as `builtin.X(...)` or in a kind reference, never as a value.
  `use @compiler(builtin)` anywhere else is an error.
- Target primitives are IR types and ops (`fn.ir`), not `builtin`.
- Compiler primitives, the complete list: the IR types and ops; the type builders `builtin.integer(N, lanes)`, `builtin.float(format, lanes)` and
  `builtin.mask(lanes)` (a lane count of 1 is the scalar IR type, never `vector<1xT>`); the marked host types; every `@compiler`
  binding (types, variants, fields, builtin functions) and the registry behind them; enum reflection (`variant_count`,
  `variant_index`, `variant_named`); `shape_named` (identifier to `ShapeId`); `check(cond, message)` (one generic
  definition-time error code, with the text written in the language); registration; the matcher and table builder; the
  evaluator and module ordering.
- The root file of the tree declares `api :: @intrinsics_api(N)`. A mismatch with the compiler is an error ("targets
  API 3, this compiler provides 5"). Precompiled units record the hash and API of the compiler module they were built
  against, plus the schema hash of the bound types they use, and loading a mismatching unit is an error.
- Users can write `fn.syntax` forms and use attributes, `fn.ir` and `#ir`. They can't use `@compiler`, call `builtin`,
  declare flavours, or add `Leaf` kinds (those need a builtin parser); a sub-pattern works as a user-defined kind.

## 15. Modules, ordering, the build program

- **Unit.** The compile unit is a *package*, declared by the build program with an entry file
  (`w.add_package("app", entry: "main.dark")`). Its files are the entry plus the files it adds with
  `@paste(..., as: .module)` (or a directory added with `w.add_dir`), parsed lazily as they are reached; the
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
- `build.dark` with `build :: fn(w: Workspace)`; without it the toolchain's default build program runs. The default
  is written in the language, ships with the toolchain, and is callable as `std.build.default(w)` for composition.
- Two phases. Phase 1 compiles and runs the build program with the bundled stdlib. Phase 2 compiles the project with
  the resulting configuration. Settings that change the grammar (the stdlib package, the edition) must be set before
  the first `add_file`; later they are frozen and setting one is an error.
- Only the root build program runs; dependencies don't run build code and can export helpers as library functions.
  There is no manifest: packages and dependencies are declared in the build program, in the language
  (`geom := w.add_package("geom", path: "../geom", hash: "...")`, `w.add_package("app", entry: "main.dark",
  deps: [geom])`). The first segment of a `use` path is a name bound that way. The resolved table (name, directory,
  hash, dependencies) is the one data artifact between the build program and the compiler, read through the usual
  `@compiler` binding. A generated lockfile (`w.lock()`) is possible; whether hashes are inline or locked is open.
  Generated text can be added without a file: `w.add_source(name, text)`.
- There is no `package.dark` and no manifest. The build script registers roots (`w.add_root("deps")`) and the entry
  of the root package; a dependency's own dependencies are found from the `use` paths in its sources, resolved
  against the roots as files are reached (a lazy graph). The build script writes a lock into the build directory: name,
  root and content hash of each resolved package. The next run verifies against it and fails on a mismatch unless an
  update flag is given; the path is configurable (`w.lock(path: ...)`) for people who want to commit it.
- After configuring, the build program can keep running as the message-loop metaprogram (a coroutine on the VM with a
  message channel) from the earlier front-end design.
- The result is cached by the build program's source hash, the toolchain version, the command-line flags, and every
  file or environment variable it read. With no `build.dark` and unchanged inputs the VM does not run at all. The
  configuration hash feeds the table and parse cache keys.
- The trust model is Jai's: a user's `build.dark` has full power. Capability limits (network, filesystem) are later.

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
  must exist, so only these imports can block the parse. A plain `use` brings names only and never waits. Trusted
  packages (section 23) are parsed before any file, so their forms never block.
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
pause on a key, and a stage finishing signals that key.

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
the hot path.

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
- Expressions use precedence climbing with `Expr` frames as the operator stack.
- Depth limit: a frame-capacity check reports one error and never overflows the stack (replaces the DIL parser's
  nesting counter).
- Speculation: a checkpoint is `(frame depth, node len, capture len, token pos)`; rollback truncates all four.
- Error recovery: pop frames to the nearest `Item` or `Block` frame and skip to its sync tokens.
- Pause rule: production code pauses only in the import and wait states (no check elsewhere). A chaos mode forces a
  pause at every state boundary, in tests.

### Tree

- Nodes are built in post-order directly (no event log, no second pass): children are emitted before their parent. A node
  id is its emission order; a subtree is the contiguous id range ending at the node, and a subtree size is one `u32` per
  node. Wrapping (a binary operator, recovery) uses `checkpoint()` and `wrap_since(checkpoint, kind)`.
  ```text
  Node { kind: u16, arity: u16, tok_start: u32, subtree: u32, children: u32 }    // about 16 B, to be measured
  ```
- Children are a side array of 4-byte entries in slot order (token flag in the top bit, as in the DIL CST). A form that
  permutes its captures still has fixed slots. An absent optional capture is a one-node `None`; a repeated capture is a
  `List` node whose children are the elements. Leaves are `kind + token`.
- One lossless tree: the token buffer stays the source of truth and a node stores a token range, so the printer and the
  language server walk ranges and descend into children for the gaps. There is no separate AST. A node with trailing
  tokens (a closing `}`) gets an end in a small side array.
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

A generic function names its type parameters with `$T` binders in the parameter list. The IR's `<T: ...>` header is
not used in this language (it stays the IR's own text syntax, section 4).

```text
first :: fn(xs: Slice($T)) -> ?T { ... }                  // $T introduces T; later uses are plain T
zip   :: fn(a: Array($T, $N), b: Array($U, N)) -> Array(Pair(T, U), N) { ... }
```

- **Binders.** `$` only marks the introduction: the first occurrence in the parameter list, left to right, which may
  be nested inside a type expression. The binder is in scope for the rest of the signature and the body. A second `$T`
  in one signature is an error ("`T` is already bound, write `T`"). `$` is not an identifier-start character (it may
  continue one, `a$b`), so `$T` lexes as `$` then `T` (section 2). A binder and a parameter with the same name are an
  error. `$T` alone is a type binder; a comptime value binder in a type takes its type from that type's declaration
  (`Array($T, $N)`), and a standalone comptime value parameter is written `$N: UInt` *(placeholder: details)*.
- **Defaults.** A type or value binder in a type's parameter list may have a default, which may use the binders before it:
  `Simd :: struct($T: type, $Lanes: Lanes = get_target_simd_len(T), $Scalable = false) { ... }`. It is used when the argument is left out,
  and an argument given by name (`Simd(f32, Scalable = true)`) skips the ones before it that have defaults.
- **Naming a binder at the call.** `Name = value` anywhere in the argument list, where `Name` is a binder of that
  function: `make(T = i32)`. The same form sets an associated type in a trait or type application:
  `Iterator(Item = i32)`. Anonymous binders (below) have no name and can't be given this way.
- **Solving a call.** (1) Named binders are fixed first. (2) Arguments, left to right, unify with their parameter
  types. (3) If the result type still mentions an unbound binder, the expected type unifies with it: a typed
  variable (`a: i32 = make()`), a typed parameter, a function's declared result, a typed field. Unification is exact
  and structural (`?T` against `?i32` gives `T = i32`); no search for conversions. Literals default late (the existing
  rule). (4) A binder still unbound is an error naming it and the three fixes. A conflict between sources is an error
  at the mismatch. The checker's pending nodes already carry an expected type.
- **Bounds.** A trailing `where` clause holds comptime boolean expressions over the binders:
  `sum :: fn(xs: Slice($T)) -> T where Numeric(T) and Into(T, U) { ... }`. A trait is a comptime function (section 20),
  so a bound is an ordinary call. `:` always means "has type" and is not used for bounds.
- **Trait as a parameter type.** `a: Numeric` means "some type satisfying `Numeric`": an anonymous binder per such
  parameter, like Rust's `impl Trait`. It desugars to `a: $T0 where Numeric(T0)`; the binders are numbered in order
  and lower to the IR header like any other. In a parameter position a trait is always static; as a field type it is
  an error (there is no dynamic dispatch). A trait function's first parameter is the subject: `a: Into(f64)` fills
  the remaining parameters and leaves the subject implicit; in a `where` the full call is written `Into(T, f64)`.
- **Combining traits.** `&` (both) and `|` (either) are ordinary overloaded operators on trait values, resolved by
  operand kinds after the parse: trait with trait gives a trait, type with type gives a union type, a mix is an error.
  `Key :: Numeric & Hashable` is a plain constant.
- **`.Type` and `.Info`.** Two members the compiler owns, of every expression. `.Type` is the type of the expression, in a type position and
  in a value position alike: `fn(a: Numeric, b: a.Type) -> a.Type` (`a.Type` is the type of `a`). In a type position it is evaluated without
  running anything and is limited to a path of names and fields in scope, so signatures elaborate left to right; `f().Type` is an error. It
  chains with associated types (`a.Type.Wide`). `.Info` is the record of a type (section 25), a read-only view (`-> in TypeInfo`): `T.Info`
  for a type `T`, and `a.Info` (the same as `a.Type.Info`) for a value, so `T.Info.size` and `a.Info.name`. `Type` and `Info` can't be
  declared as a field, method, variant or associated name, unless written as a raw identifier (`r#Info`, section 2): `x.r#Info` is the user's
  member and `x.Info` is always the record. Fields, methods, functions and variants are camelCase and only associated and nested types are
  PascalCase, so the two reserved names can only clash with an associated or nested type.
- **Type functions.** A pure comptime function returning a type or a trait (`Array :: fn($T: type, $N: UInt) -> type`).
  A parameter type may use only earlier parameters; the checker evaluates a type function as soon as its arguments
  are known. A free type function in a signature is opaque at definition, so a body relying on its result is checked at
  instantiation; an associated type (section 20) is checked at definition.
- **IR mapping.** Binders become header parameters in order of first appearance, with their bounds; `fn.ir` bodies
  take the same binders in their parameter list.

## 20. Traits and extensions

### Traits are comptime functions that register requirements

```text
Bark :: fn.trait(r: Requires($T)) {            // `r` is where requirements are registered; $T is the subject
    r.method("bark", () -> str)                // a function with a receiver (the signature leaves it out)
    r.method("volume", () -> u8)
    r.field("name", str)                       // a required field
    r.assoc_type("Mood")                       // a required associated type
    r.op(==, (T) -> bool)                      // a required operator overload
    r.extends(Named)                           // another trait's requirements, merged in
    r.require(T.bits >= 8, "needs at least 8 bits")     // a comptime condition, with its reason
}

where Bark(T)                                  // a call supplies the subject; the context is made for it

Numeric :: trait(T) {                          // sugar for the same thing
    Wide: type                                 // associated type
    zero :: fn() -> T                          // required function (no body)
    + :: fn.op(a: T, b: T) -> T
}
```

- A trait is a comptime function of the flavour `fn.trait`. Its first parameter is the context `Requires($T)`, which
  carries the subject; further parameters follow (`Into :: fn.trait(r: Requires($T), U: type)`, called `Into(T, U)`).
  There is no return value: the context at the end of the body is the result, so there is no chaining and no `.end()`.
  `Name :: trait(T) { ... }` is sugar that writes these calls: a declaration flavour like `struct` and `enum`, so a trait is
  declared with the same `Name :: flavour(...) { ... }` shape as everything else. Extra parameters follow the subject
  (`Add :: trait(T, Rhs: type = T) { ... }`), an associated type is a bodiless `Output: type`, and supertraits are a
  `where` clause (`Ord :: trait(T) where Eq(T) { ... }`).
- `method` takes a receiver and `function` is static (`fn` is a keyword). Slot order for `dyn` is registration order.
  `r.method(..., static: true)` keeps a member out of a vtable.
- **One body, two modes.** In *Check* mode (the subject is a concrete type) the registration calls look the member up in
  the type's member table and record any failure with its reason. In *Collect* mode (the subject is the opaque binder of
  a generic) they only record the requirement, and that list is what a generic body may use (checked at definition) and
  what a vtable is built from. Collection stops at the first step that needs a concrete subject (`for f in fields_of(T)`):
  what was registered before it is still known, the rest is checked at instantiation, and the result carries
  `complete = false`.
- Satisfaction is structural: a type satisfies a trait if it has the members with exactly the required signatures; an
  optional `extend T: Trait` declaration checks and documents it, and `@explicit` makes it mandatory (below). Trait functions
  must be pure (the effect check); that is what makes the results cacheable. Provided members are registered with `provide`
  (below).

### Trait sugar, provided members and conformance

```text
Shape :: trait(T) {                                            // sugar for the builder form
    area :: fn(self) -> f64                                    // no body: required
    perimeter :: fn(self) -> f64
    describe :: fn(self) -> str { "area " + str(self.area()) } // a body: provided, every satisfier gets it
}

extend Square: Shape {                                         // the checked declaration: write the members AND verify them
    area :: fn(self) -> f64 { self.side * self.side }
    // perimeter missing: the error is at this block, listing everything missing, with a stub
}

Drop :: fn.trait(r: Requires($T)) {                            // satisfied by a function marked `@drop` (section 26), whatever its name
    r.has_drop()
}
```
- **Satisfaction is structural, and a declaration is the optional enforcement.** A type satisfies a trait if it has the
  members with the required signatures, so no declaration is needed and there is no ceremony; operators keep working (a `+`
  overload satisfies `Add`). `extend T: Trait { ... }` writes the members for a trait and checks them: the error is at the
  block and lists every missing requirement with a stub, so the trait is the checklist (the language server fills in
  stubs). A use-site error says what is missing and suggests the declaration.
- **`@explicit`** on a trait makes declaration mandatory: only an `extend T: Trait` satisfies it, and the orphan rule applies
  to that declaration (it lives in the trait's package or the type's). Use it for traits where accidental satisfaction is
  wrong: `@unsafe` marker contracts (`Zeroable`, a thread-sharing marker). `Drop` doesn't need it: the `@drop` mark is the declaration.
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
Debug :: trait(T) { fmt :: fn(self, f: inout Formatter) { debug_walk(self, f) } }       // the default walks the fields

Debug :: fn.trait(r: Requires($T)) {                                                  // the generator form: a loop over fields
    for field in fields_of(T) { r.require(Debug(field.type), "field `" + field.name + "` must be Debug") }
    fmt :: fn(self: T, f: inout Formatter) { debug_walk(self, f) }
    r.provide("fmt", fmt)
}
debug_walk :: fn(x: $T, f: inout Formatter) where Struct(T) {
    f.write(name_of(T)); f.write(" { ")
    #for field in fields_of(T) { f.write(field.name); f.write(": "); x.(field).fmt(&f); f.write(", ") }   // unrolled per type
    f.write("}")
}
extend i32: Debug { fmt :: fn(self, f: inout Formatter) { f.write(int_to_text(self)) } }         // leaves are written by hand
extend Point: Debug { fmt :: fn(self, f: inout Formatter) { ... } }                                 // an explicit one overrides the default
// a struct with a `*u8` field: error: field `handle` must be Debug: `*u8` has no `fmt`
```
The recursive case (a type holding a box of itself) treats a cycle as satisfied while the check is in progress. At run time an
`Any` is printed by a separate walker over its type record (section 25).

### Member tables and the satisfaction cache

- Each interned type has a **member table**: its functions and operator overloads (by name and signature), associated
  types and constants, built from package declarations. Completion, hover and "did you mean" read it.
- Each (trait, type, visible-extension-set) result is memoized in a small per-type vector. The trait body runs once in
  Check mode (a lookup in the member table for each registration). Most files have one visible set, so most types
  have one entry. A failure keeps its missing members or reasons for diagnostics ("`f64` doesn't satisfy `Hashable`:
  missing `hash(f64) -> u64`; `hash_bits` has a similar name").
- Entries are lazy and are invalidated by the interface hashes of the type's and the trait's packages. A package's
  cached interface holds the entries for its own types and its own extensions; others are computed on demand and
  cached by the build. The reverse query (which traits does `T` satisfy) runs only the traits in the current file's
  scope and caches the answer.

### Dynamic dispatch

```text
Dyn :: fn($Tr: Trait) -> type { return struct { data: Ptr(u8), table: Ptr(VTable(Tr)) } }    // a fat pointer: two words
dyn_type :: fn.syntax(dyn, t: .type) -> type { builtin.node.type_app(Dyn, t) }              // sugar: `dyn Shape`

total :: fn(shapes: Slice(dyn Shape)) -> f64 { ... }     // static dispatch is `a: Shape`, dynamic is `a: dyn Shape`
d := p.as_dyn(Shape)                                      // explicit, with the satisfaction check `Shape(T)`
d.area()                                                  // UFCS: a load of the slot and an indirect call
```

- `Dyn(Tr)` needs the *complete* requirement list of `Tr` (Collect mode), because a vtable is built from it. A trait
  whose collection stopped early is rejected with a help that names the step.
- **Object safety.** Included: methods with a receiver, without `$` binders, not returning `Self`, with no `Self` in
  other parameters. Not included: static members, generic methods, and `Self`-taking or `Self`-returning methods.
  `Dyn(Tr)` is an error naming the offending member unless it is marked `static: true`. Associated types must be fixed to
  form the type (`dyn Iterator(Item = i32)`).
- `VTable(Tr)` has a header (size, align, drop, a type-info pointer) and one slot per member with `Self` erased to a byte
  pointer. One constant table exists per (concrete type, trait), emitted on demand where a coercion is reachable and
  deduplicated by that pair. Members of the trait value are the methods of `Dyn(Tr)`: UFCS finds them by the member-first
  rule and lowers to the slot load and the call. The IR side exists (constant globals with relocations, `func.call_indirect`,
  JIT devirtualization of constant tables: `examples/dil/vtable.dil`), so a call on a known concrete type is direct.
- The table is built where the coercion happens, from the witness visible there; every `Dyn` value carries its own table,
  which avoids the key-type mixing of static generics. `Dyn(A & B)` is one table with both member lists; upcasting is not
  in v1. `Dyn` is a borrowed view; an owning box would call the `drop` slot (with the ownership design).
- Needs a compiler-tree primitive that builds a struct type from a list of fields (for `VTable(Tr)`).

### `extend`

```text
extend Array($T) where Numeric(T) {          // $T and the bound apply to every member
    Item :: T                                // associated type
    zero :: fn() -> Self { ... }             // static: Array(T).zero()
    sum  :: fn(self) -> T { ... }            // `self`: first parameter, of type Self
}

extend Numeric { twice :: fn(self) -> Self { self + self } }    // blanket: extend $T where Numeric(T)
```

- `extend` is an entry form (it starts with a literal token). Inside the block `Self` is the extended type and a
  leading `self` is the first parameter; a function without `self` is static (`Type.f(...)`). Sibling members,
  associated types and `Self` are in scope unqualified. Members are type-scoped: they are not free functions at file
  scope.
- It may add functions, operator overloads (`fn.op`), associated types and constants. It may not add stored fields.
  `trait` bodies use the same member syntax, and defaults go in `extend Trait { ... }`.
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
- `a.add` without a call is an error in v1 (a bound method needs closures).
- `4.add(1)` must lex as `4`, `.`, `add`: a fractional part needs a digit after the dot (section 2; a lexer test is
  pending).

## 22. Operators

### Lexing and fixity

- An operator token is a maximal run of operator characters (the set in `char_utils.rs`: ASCII `/ = - + * % < > ! & | ^ ~ . ?`
  plus the Swift-style Unicode ranges). A `.` is part of the run only if the run starts with one (`..`, `...`, `..<`,
  `.+`); `+.+` lexes as `+` then `.+`, and a lone `.` is member access. The lexer never consults the grammar.
- Fixity is chosen from whitespace (Swift's rule): a token's left side is *bound* if it has no leading space, its right
  side is bound if the next token has none. Unbound left and bound right is prefix, bound left and unbound right is
  postfix, otherwise infix. Delimiters count as whitespace: the left side is unbound if the
  previous token is an opening delimiter, a comma, a semicolon, a colon, or there is none; the right side is unbound
  if the next token is a closing delimiter, a comma, a semicolon, a colon, or there is none. Both bits derive from
  `has_leading_space` and the token kinds, so the lexer needs no change.
- The choice is strict, with no fallback: if the chosen fixity is not declared for the token,
  it is an error with a help ("`<+>` has no prefix form; write `a <+> b`"). Adding a fixity then only turns former
  errors into parses and never changes the meaning of valid code.
- `<` and `>` are plain operators (generics use `$T`), so there is no `>>` splitting. There are no word operators (`and`,
  `or`, `not`): only symbol runs are operators.
- *(Proposed.)* Two rules for operators next to pointers and `.`: an operator run that is not declared in a prefix position
  is split into the longest declared prefix operators from the left (`**p`, `&&x`; a declared `**` still wins), and an
  operator with no space on its left and an immediately following lone `.` is postfix (Swift's rule), so `x?.y` parses as
  postfix `?` then `.y`. Without the second rule `x?.y` would be infix, which corrects an earlier claim.

### Declaring an operator

```text
+   :: @operator(.infix, group: .addition)
-   :: @operator(.infix, group: .addition)
-   :: @operator(.prefix)                                   // same token, another fixity
&&  :: @operator(.infix, group: .logical_and, lazy: .rhs)
<+> :: @operator(.infix, group: .addition)                  // a user token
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
  Group    :: enum { shift, multiplication, addition, range, comparison, logical_and, logical_or, assignment }
  Laziness :: enum { none, rhs }
  Operator :: struct { token: Token, fixity: Fixity, group: ?Group, lazy: Laziness = .none, name: str = "", base: ?Token = none }
  ```
- Groups are a fixed stdlib enum in v1, tightest to loosest after postfix and prefix: `shift`, `multiplication`,
  `addition`, `range`, `comparison` (non-associative: `a < b < c` is an error), `logical_and`, `logical_or`,
  `assignment` (right-associative). Bitwise operators follow Swift, not C (`&` with multiplication, `|` and `^` with
  addition), so `a & b == c` means `(a & b) == c`. Prefix and postfix bind tighter than every infix group and need no
  group. User-defined groups are later (they need partial-order merging across imports). The parser's binding powers
  are dense integers derived from the group order, in the same layered tables as forms.
- `name:` is the word error messages use ("no addition (`+`) for (Vec2, i32)"), and `base:` names the operator a compound
  assignment derives from (`+= :: @operator(.infix, group: .assignment, base: +)`: `a += b` is `a = a + b` unless
  overloaded). There is no `trait:` field: operators are not linked to traits (section 20).
- `lazy: .rhs` is a property of the operator, so every overload agrees. The overload's parameter is an ordinary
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

## 23. Trust: syntax and permissions

### Trusted syntax list

- The build script holds a list of trusted packages (`w.trust_syntax(pkg)`, `w.untrust_syntax(pkg)`). The stdlib is on
  it by default and can be removed, so syntax has no stdlib exception. Only the root script edits it, it is frozen
  before the first file is registered, and it is ordered: a trusted package sees only the trusted packages listed
  before it. A dependency can't promote itself.
- **(Pending confirmation of the meaning of "global")** The forms of trusted packages are layer 0 of every file's
  grammar: active with no `use`, never blocking the parse, with one base table cached by the hash of the list. Names
  are never implicit: a trusted package's functions and types still need a `use`. Trusted packages are parsed first,
  in list order. Any other package's forms need an explicit syntax import (`use.syntax`, placeholder).
- The trust list controls grammar visibility only. The compiler-tree privileges of section 14 (`builtin`, `@compiler`,
  `@intrinsics_api`) still belong to the stdlib package selected by the driver.

### Permissions for external packages

- Permissions govern code that runs at compile or build time (the build script, comptime functions, `#run`, functions
  producing `@paste` sources) from **external** packages only. The root package, and packages the build script marks
  `own: true`, run with everything allowed and no checks. The class comes from the build script, so a dependency
  can't mark itself own. The stdlib is external but pre-granted what its build helpers need *(placeholder)*. A compiled
  program's runtime is not sandboxed. Form bodies stay pure whatever the grants.
- Capabilities: `fs.read(globs)`, `fs.write(globs)` (default: the build directory only), `net`, `env`, `process`,
  `clock`, `random`, and `native` (= `asm` | `ffi`, which implies all; not the language's `unsafe`, section 27). Granted per package by the root script:
  `w.grant("codegen", .fs_read("src/**"), .fs_write(build_dir))`, `w.grant("legacy_native", .all)`. The default is none.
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
  language `unsafe` code in a package (`w.forbid_unsafe(pkg)`, section 27).
- Files read by comptime code join the unit's cache key with their content hash. `clock`, `random` and `env` make a
  result uncacheable unless granted explicitly. Effect sets are part of a package's interface hash. Per-package limits
  (`w.limit("pkg", fuel: ..., mem: ...)`) use the VM's fuel and allocation tracking.
- Diagnostics name the chain ("`gen.tables` needs `fs.read` through `std.fs.read_all`; package `gen` has no grant;
  grant it in `build.dk`").

## 24. Numbers (the integer layer)

Status: SInt/UInt/Mask with lanes are decided; the rest of this section is *proposed* until marked otherwise in
section 30. Scalars are the lane count 1, so one set of operators covers every width and lane count (the IR's `arith`
ops accept scalars or vectors of them).

```text
builtin :: use @compiler(builtin)

// the compiler's builders live in one namespace per family: `make` builds the type, `spec` describes it, `is` tests it
SInt :: fn($N: usize, $Lanes: usize = 1) -> type { return builtin.integer.make(N, Lanes, .signed) }     // an IR `iN`, or `vector<Lanes x iN>`
UInt :: fn($N: usize, $Lanes: usize = 1) -> type { return builtin.integer.make(N, Lanes, .unsigned) }
Mask :: fn($Lanes: usize = 1) -> type            { return builtin.mask.make(Lanes) }
Float :: fn($F: FloatFormat, $Lanes: usize = 1) -> type { return builtin.float.make(F, Lanes) }
isize :: builtin.index.make(.signed)          usize :: builtin.index.make(.unsigned)
bool :: Mask()
i32 :: SInt(32)     u8 :: UInt(8)     i32x4 :: SInt(32, 4)     f32 :: Float(.f32)     f32x8 :: Float(.f32, 8)
```

The code is `crates/frontend/src/stdlib/base.dk` (`ops.dk` declares the operator tokens; the operators are `fn.op` over inline IR, all `@inline`).

- A comptime value parameter may have a default; an omitted argument takes it, and `SInt(32)` and `SInt(32, 1)` are one
  instantiation. `Float` takes a format and not a bit count (`bf16` and `f16` are both 16 bits); `Mask` has no width.
- Generic code reaches the pieces through `extend` (`SInt($N, $K) { Scalar :: SInt(N); Unsigned :: UInt(N, K); bits :: N;
  lanes :: K; splat; zero; min; max }`), not through a separate `Simd` type. Kinds are traits (`Signed`, `Unsigned`,
  `Integer`) answered from the type info of section 25.
- One body per kind covers every width and lane count; IR appears only at the leaves. Multiplication and conversions are
  written in the language (`a.to(Wide) *% b.to(Wide)`, then check that it fits).
- **Overflow (proposed).** `+ - *` and prefix `-` are checked and trap with a message (`cf.assert`), in every build, and
  the optimizer removes the checks it can prove. `+%` wraps and `+|` saturates (Zig's spelling); `overflowing_add` and
  friends return `(value, bool)`. A vector `+` traps if any lane overflows.
- **Comparisons.** `.==`, `.<` and the rest are lane-wise and return `Mask(lanes)` (a plain `bool` for scalars); `==`
  returns one `bool` (all lanes equal); `<` exists for scalars only. `.&` and `.|` combine masks. `any`, `all` and `select`
  are functions.
- **Division and shifts (proposed).** `/` rounds toward zero and `%` takes the dividend's sign; both trap on zero and on
  `MIN / -1` (any lane). The shift amount is the unsigned counterpart of the same width and lanes and must be below the
  width, else trap; `<<%` masks it. `>>` is arithmetic for `SInt` and logical for `UInt`. Rotates, `popcount`,
  `leading_zeros`, `trailing_zeros`, `byte_swap` and `reverse_bits` are functions over the IR's intrinsics.
- **Conversions (proposed).** None implicit, and no mixed-signedness operators. `x.to(T)` (lossless only), `x.try_to(T)`
  (`?T`), `x.wrap_to(T)`, `x.sat_to(T)`, and `x.bits_as(T)` for a same-width reinterpretation. Float conversions follow.
- **Literals (proposed).** An integer literal is an arbitrary-precision comptime value that takes the type its context
  asks for if it fits (an error otherwise); with no context it defaults to `i32`, late. Suffixes (`5u8`) fix the type. A
  prefix `-` on a literal folds into it (`-128i8` is valid). `v + 1` broadcasts through a mixed-operand overload.
- **`usize` and `isize` (proposed)** are their own lane types over the IR `index` (memrefs index with it), with explicit
  conversions to fixed widths.
- **Ranges (proposed).** An integer type may hold fewer values than its width allows: `Range(u32, 0, 100)` is `0 <= N <= 100`,
  `NonZero(T)` is `Range(T, 1, ~0)`. The range is part of the integer type (`builtin.integer.within(T, lo, hi)`, with
  `low_of(T)`, `high_of(T)` and `Base(T)` beside it), so it follows a value through variables, parameters, fields and generics,
  and nothing is carried at run time: the IR sees a plain `iN`, and the bounds are a hint to the optimizer (LLVM's `range`).
  - A range with `lo > hi` wraps: `lo` up to the largest value, then the smallest up to `hi`. That is how `NonZero(i32)` says
    "everything but 0" with two numbers (`~0` is `-1`, so `Range(i32, 1, -1)`), and an unsigned `~0` is its largest.
  - Restricting a restricted type intersects the ranges; if the result is not one run, it is an error.
  - A restricted type converts to its base type for free (same storage). The other way is checked: `NonZero(u32).new(x)` gives
    `?NonZero(u32)`, and `unsafe` skips the check (the VM asserts the range in a debug build, as it checks other unsafe code).
  - **Operators give back the base type**: `a + b` of two `NonZero(u32)` can be 0, so the integer operators take the base of
    their operands (`(a: Integer, b: Base(a.Type)) -> Base(a.Type)`) and the range is lost unless a library overload keeps it
    (a checked `*` of non-zero unsigned integers is non-zero).
  - **The free patterns.** The patterns of the width that the range does not hold are one run after `hi`, so `niche_of(T)` is
    that run's first pattern and its length. `bool` is `Range(u8, 0, 1)`, a pointer is `Range(address, 1, ~0)` (`*T` is
    non-null), an `iN` that does not fill its storage is `Range(storage, 0, 2^N - 1)`, an enum's tags are `Range(u8, 0, n - 1)`.
    `?T` keeps `T`'s storage and uses the sentinel the free patterns give (see section 5, optional values).
  - **The algorithms** are plain functions in `crates/dil/src/parser/ir/range.rs`, which the compiler's builders call: `IntRange::intersect` is `within`
    (the result must be one run), `IntRange::free` is `niche_of`, `optional_sentinel` picks where `?T` keeps none (a range: the first free pattern after `hi`; no range
    and a width that does not fill its storage: all ones of the storage; a full-width integer: none), and `packed_field` and `optional_packed_field` give the bits a packed
    field takes and what it stores (`x - lo`). They are tested against brute force for every range of the small widths, and the VM's check against them.
  - **In the IR** a restricted integer is a plain `iN`; where a value is made the front end writes `arith.assume_range %x {lo, hi}`, and on the
    parameters and results of its functions `{lo, hi}` (bit patterns in unsigned order, wrapping when `lo > hi`). They lower to `llvm.intr.assume` for LLVM, which
    folds comparisons against the range, plus LLVM's own `range` attribute on the argument and the result, and to a `cf.assert` in the VM that names the value
    (`attributes.md`, "Ranges"). `Range` has `holds`, `new` (checked), `new_unchecked` (`unsafe`, `builtin.integer.assume`) and `get` in `base.dk`.
- **VM and JIT.** Integers of any width up to the arithmetic limits and vectors of wide integers run in both. Wide
  integers (over 128 bits) are written to and read from memory (size padded to 16, alignment 16), and a fixed vector has
  a layout when its total size is a power of two (LLVM pads any other, so it has none here); a `memref` of either lowers.
  Whether the JIT compiles every wide-integer operation natively or keeps some in the VM is unchecked.

## 25. Type information

A Jai-style record per type, used for introspection at compile time and at run time.

- **Comptime and runtime from one layout.** At compile time `type_info(T)` is answered from the type interner (the `type`
  value is the id). At run time it is a pointer to a static record in a blob. One layout function produces both. A type
  that is comptime-only (marked) has no runtime record.
- **The record.** A 16-byte header (tag, flags, align, size, name as a self-relative offset) and a payload that depends on
  the tag; strings and pointers are self-relative offsets, so the blob is position-independent. Records are emitted on
  demand, only for types reachable from a `type_info(T)` call (the transitive closure over members), deduplicated by the
  interner. For an instance of a type constructor the record also holds the constructor and its arguments (`SInt` with
  `32, 1`), so `info.ctor == SInt` replaces name tests and generic code can read `args`.
- **Where the information comes from.** The IR is signless and structural (`SInt(32)` and `UInt(32)` are both `i32`, and
  a transparent type lowers to the bare field type), so the information comes from the language type: derived from the
  declaration for structs, enums, unions, arrays, pointers and functions, and declared with `@type_info(...)` by library
  primitives (`SInt`, `UInt`, `Mask`, `Float`). `Signed(T)` is a test on that record.
- **Declaring a record by hand: `@type_info(...)`.** The compiler derives the record of a struct, enum, union, array,
  pointer or function from its declaration. It can't derive the meaning of a library primitive from its shape:
  `SInt(32)` and `UInt(32)` are both `struct(transparent)` over an IR `i32`, with the signedness and lane count only in
  the library. So such a type states its record, as an attribute on the type-constructor expression:
  `@type_info(.integer(signed: false, bits: N, lanes: Lanes)) struct(transparent) { ... }`. The argument is a value of a
  compiler-bound enum of record kinds (`.integer(signed, bits, lanes)`, `.float(format, lanes)`, `.mask(lanes)`,
  `.pointer(to)`, ...), and the compiler copies it into the record (the `Int` tag, the `signed` flag, bits and lanes). It
  checks the spec against the layout: `bits * lanes` must match the size of the representation, so a spec that says 32
  bits for a `raw: i64` is an error. Only library primitives need it; `Signed(T)`, `lanes_of(T)` and `T.Info` reflection
  read what it wrote.
- **IR first.** The language's own struct and enum forms don't exist yet, so the record is defined in IR (a `type.def`
  with a tagged union payload) and `type_info` is a compiler-provided function. The language-to-IR mapping is one to one
  (section 4), so when the language can declare `TypeInfo` it must produce the identical IR type; a test compares the two.
  First slice: integers, floats, masks, pointers, arrays, plain structs (members with names, types and offsets), and
  `ctor` and `args`. Enums with value names, functions, attributes and argument names come after.
- **The record in the language.** A 16-byte header written once, member structs that start with it (`using head`), and
  one `enum(c, u8)` over them. The enum adds the tag; the union of the member structs follows it, so a record is 32 bytes
  (checked in the IR: header 16, payload at offset 4, largest variant 28, alignment 4):
  ```text
  Flags :: struct(packed) { is_packed: bool, is_transparent: bool, comptime_only: bool, signed: bool, huge: bool, has_origin: bool, has_attrs: bool, copy: bool }   // one byte

  Header :: struct {
      flags:       Flags,
      align_log2:  u8,
      extra:       Extra,               // 16 bits for a small per-kind value: `IntExtra { restricted }`, `ArrayExtra { form }`, `RecordExtra`, `FunctionExtra`, `VariantsExtra`
      index:       u32,                 // this record's own number in the array
      size:        u32,                 // 0xFFFFFFFF with `huge`: the real size is in the cold table
      name:        RelStr,              // the display name: `i32`, `Array(i32)`
  }

  IntInfo      :: struct { using head: Header, bits: u32, lanes: u32 }                       // `signed` is in the flags
  FloatInfo    :: struct { using head: Header, format: FloatFormat, lanes: u32 }
  MaskInfo     :: struct { using head: Header, lanes: u32 }
  PointerInfo  :: struct { using head: Header, to: TypeRef }
  ArrayInfo    :: struct { using head: Header, len: u32, elem: TypeRef }                      // `huge`: the real length is cold; `form` is in `extra`
  RecordInfo   :: struct { using head: Header, members: RelSlice(Member) }                    // layout and is_union are in `extra`
  VariantsInfo :: struct { using head: Header, variants: RelSlice(Variant), tag_type: TypeRef }
  FunctionInfo :: struct { using head: Header, params: RelSlice(Param), result: TypeRef }

  TypeInfo :: enum(c, u8) {
      int(IntInfo),  float(FloatInfo),  mask(MaskInfo),  pointer(PointerInfo),
      array(ArrayInfo),  record(RecordInfo),  variants(VariantsInfo),  function(FunctionInfo),
      opaque(Header),
  }
  ```
  - **Why 32 bytes:** every field has alignment at most 4, so the union is 4-aligned and the tag takes a 4-byte slot,
    not 8. Two records fit a 64-byte cache line without straddling, and `index * 32` is a shift.
  - **Moved out of the hot record** (to the cold region, read by index): the origin of an instance of a type constructor
    (`origin_of(info)`, present when `has_origin`), sizes of 4 GiB or more, and array lengths of 2^32 or more (`huge`).
    The accessors `size_of` and `len_of` hide the escape.
  - References to other records are `TypeRef`, a dense `u32` index into the record array (members, variants, params and
    strings stay self-relative slices). The blob has a header and three regions: the hot records array, the string pool
    and the cold data (members, origins, huge sizes); it records the info level and a hash of the target.
  - With a nested `enum(c)` layout the member structs are real types: a `Ptr(IntInfo)` is the record address plus 4, and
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
  TypeRef :: struct(transparent) { index: u31 }                  // resolves to base + index * 32; a reference that may be empty is `?TypeRef`: the free pattern, still 4 bytes

  Member  :: struct { name: RelStr, type: TypeRef, offset: u32, flags: u32 }
  Variant :: struct { name: RelStr, value: i64, payload: TypeRef }           // payload is null for a plain variant
  Param   :: struct { name: RelStr, type: TypeRef, mode: Mode }

  // the cold region, read by index and only when the flags say there is something
  Origin    :: struct { index: u32, ctor: RelPtr(Ctor), args: RelSlice(Arg) }    // sorted by `index`; `has_origin`
  Ctor      :: struct { name: RelStr, path: RelStr }                              // `std.number.SInt`
  Arg       :: struct { is_type: bool, type: TypeRef, value: i64 }
  HugeEntry :: struct { index: u32, size: u64, len: u64 }                         // sorted by `index`; `huge`
  RangeEntry :: struct { lo: u128, hi: u128, index: u32 }                         // sorted by `index`; `restricted` in an integer's `extra`: the bit patterns of its range

  BlobHeader :: struct {
      magic: u32, version: u32,
      target:  u64,                       // a hash of the target triple: the layout is baked for it
      level:   InfoLevel,                 // none, minimal, full (a build setting, `build.dk`)
      records: RelSlice(TypeInfo),        // hot, 32-byte stride, indexed by TypeRef
      names:   RelPtr(StrData),           // cold: the string pool
      members: RelPtr(u8),                // cold: member, variant and param arrays
      type_attrs: RelSlice(TypeAttr), member_attrs: RelSlice(MemberAttr),   // cold, sorted by record
      origins: RelSlice(Origin),          // cold
      ranges:  RelSlice(RangeEntry),      // cold: the range of each restricted integer
      huge:    RelSlice(HugeEntry),       // cold
  }

  Any :: struct { type: *TypeInfo, data: *u8 }                  // `in Any` is a view, `Any` an owner (section 26); stdlib any.dk
  extend Any {
      view :: fn(x: in $T) -> in Any { ... }                     // a view of x, no allocation
      box  :: fn(x: move $T) -> Any { ... }                      // an owner, allocated through the context (`from(.ctx)`)
      is   :: fn(self: in Any, $T: type) -> bool { return self.type == addr_of(T.Info) }
      get  :: fn(self: in Any, $T: type) -> ?in T { ... }
  }

  // readers: comptime functions, folded when T is concrete
  size_of   :: fn(T: type) -> u64 { h := T.Info.head; return if h.flags.huge { huge_of(h.index).size } else { h.size as u64 } }
  align_of  :: fn(T: type) -> u64 { return 1 << T.Info.head.align_log2 }
  Signed    :: fn(T: type) -> bool { return match T.Info { .int(i) => i.head.flags.signed, _ => false } }
  fields_of :: fn(T: type) -> Slice(Member) { return match T.Info { Record(r) => r.members.items(), _ => panic("not a record") } }
  origin_of :: fn(T: type) -> ?Ptr(Origin) { ... }               // a lookup in the cold table
  ```
  Open: the exact encoding of `extra` (array form; record layout and is_union), the `match` pattern syntax that binds a
  variant's struct as a reference (`Int(i)`), and the `if` expression used in `size_of`.
- **The IR's `type` dialect** (`type.def`, `type.trait`, `type.if`/`type.yield`) stays the mechanism for kind dispatch
  *inside* IR bodies (integer against float, an exact type), resolved at specialization. It can't see signedness or
  constructor identity. The split: language-level questions (overload selection) from type info at comptime; kind
  dispatch inside a body from `type.if`. A small extension is proposed: shape queries (`"vector"`, `"scalar"`) so `any`,
  `all` and `select` can be one generic IR body.
- **Traits at run time: only vtables, and nothing for `Any`.** A trait is a comptime function; its requirement list, `complete`
  flag and satisfaction answers live in the compiler's cache, and its types are comptime-only (marked), so a trait has no
  runtime record. Static dispatch is resolved by monomorphization. A `dyn` value (section 20) needs the vtable only: a
  constant global with a small header (size, align, drop, a pointer to the type's record) and the slots in the trait's
  registration order, built where the coercion happens for that concrete type, on demand and deduplicated by
  (type, trait). Comptime code can still read a trait's requirements through the comptime `Requires` value.
  **Skipped for now:** any trait question on an `Any` at run time (`satisfies`, `as_dyn`). An `Any` is a payload plus a
  pointer to its type record, and `any.downcast(T)` is an identity comparison (`info == type_info(T)`, a key hash across
  blobs) that returns a typed pointer, after which dispatch is static. Later options, recorded: run-time checking would need
  method entries (name, signature, address as a relocation) in the records of types that reach `Any`, a trait function
  that is run-time checkable (it reads type info and calls registration methods only), and a cache per (trait, type); or a
  table keyed by trait identity with sorted (type index, vtable) pairs. An attribute (spelling open) leaves a type out of
  run-time info.
- **Surface syntax.** `T.Info` is the record of `T` and `a.Info` is the record of the type of `a` (`a.Type.Info`); on an expression that
  is a type the member gives the record of the type it denotes, on any other expression the record of its static type.
  A record is a safe read-only view of immortal data (a projection from a static region, no `unsafe`), so a run-time variable of kind
  `type` holds a pointer to its record, and `a.Info == T.Info` is the identity test a downcast uses (one pointer comparison, records being
  unique). `type_info(T)` stays as the one `@compiler` built-in underneath: `T.Info` desugars to it. A comptime-only (marked) type has no
  run-time record, so `.Info` on it is usable at compile time only. `.Type` is the type itself and never the record.
- **Storage (decided).**
  1. One whole-program blob, built at program assembly: units contribute facts (names, member names and types,
     constructor and arguments, `@type_info` payloads, in their cached `.dilm`) and requests (the types whose record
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
argument where it changes meaning, in Hylo's and Swift's spelling: `&x` for a mutable argument, `move x` for a transfer.

| word | in the signature | at the call | IR | facts for the optimizer |
|---|---|---|---|---|
| `in` (default) | read-only for the call | nothing | `{borrow}` | `readonly` |
| `inout` | exclusive, may change | `f(&x)` | `{mut}` | `noalias` |
| `out` | uninitialized on entry, the callee writes it | `f(&x)` | `{out}` | write-only |
| `move` | the callee takes ownership | `f(move x)` | `{own}` | |

```text
push    :: fn(self: inout [..]$T, x: move T)
consume :: fn(a: move [..]$T) { ... }
swap    :: fn(a: inout $T, b: inout T) { ... }
make    :: fn(dst: out [..]$T, cap: u64) { ... }         // `dst` is uninitialized on entry
a.push(1)                              // the receiver is implicit: `a` is borrowed `inout` for the call
swap(&x, &y)                           // `&` marks the arguments the callee may change (`inout` and `out`)
make(&buf, 16)
consume(move a)                        // `a` is dead from here
```
- **`&x` is a marker, never a value, and one marker serves `inout` and `out`.** It is valid only as a call argument (or as the root of a projection used as one,
  `f(&p.x)`), so it can never produce a reference to store, which keeps "no reference types"; the parser reads it by
  position and fixity, so it doesn't clash with the bitwise `&`. A raw pointer is made with `ptr_of(x)`, in unsafe code.
- A borrow lasts for the call or the block that made it; **nothing safe can hold one longer**. There are no reference
  types (`&T`) in safe code, no lifetimes in types, no region names in signatures.
- Results are `move` by default (the caller owns what is returned). `self` is `in` by default.
- **`move x`** ends `x`: the value goes to its destination and `x` is uninitialized until reassigned (proposed: explicit
  for named non-copy values, implicit for temporaries). On a copy type it copies and still ends the variable's use.
  `move x.field` is a partial move (the IR tracks fields). You can't move out of an `in` or `inout` parameter's contents or
  out of a slice element; `swap`, `take` and `replace` are functions over `inout`. A `@pinned` type can't be moved.
- **Copy** is an explicit opt-in on the type (`@copy`, checked: all fields are copy); primitives are copy. Structural
  satisfaction must not derive it, or an owner with a raw pointer would become copyable.
- `@pinned` marks types defined by their own address (self-relative pointers, type records): never moved or copied, always
  passed by reference.
- `match` on a place binds each part with the scrutinee's mode (a read reference for `in`, a mutable one for `inout`).

### Projections and view types

- A **projection** is a function whose result mode is `in` or `inout`: `first :: fn(xs: []$T) -> in T`. The caller gets a
  place that is valid while the source is not changed. The checker needs no annotation because of one rule: the result
  borrows from `self`, or from the only borrowed parameter. If that is ambiguous it is an error, and the function returns
  an index or an owned copy instead. It lowers to a result with one `holds`.
- A **view type** (`[]T`, an iterator over one) is an ordinary struct that holds a view, and is *contagiously borrowed*
  (the same propagation as the comptime-only marker): it can live in locals and be passed down but not stored in owned data
  and not returned except as a projection. `?in T` is an optional view.
- Long-lived links are handles or owned boxes, not references (below).
- Immortal data (type records, constants, string literals) is a projection from a static region: a function with no
  borrowed parameter may return `-> in T` only when the compiler knows the data is static. `T.Info` is such a view, so
  reading type info needs no `unsafe`.
- Closures (not designed): a borrowed capture can't escape its scope; an escaping closure captures by `move`.
- Costs, stated: no function returns a view chosen from two inputs (`longest(a, b)`); no struct holds a long-lived
  reference field; the data-oriented answer (indices, handles) is also the usual fast layout.

### Arrays and slices

| you write | what it is |
|---|---|
| `[N]T` | a fixed array, `N` a comptime value (`fn(xs: [$N]T)`): an owned value stored inline; copies if `T` is copy |
| `[]T` | a slice, a pointer and a length: a view, contagiously borrowed |
| `[..]T` | a growable array (`Array(T)`): owns heap memory, moves, `clone()` is explicit |

- Sugar forms, as for `?T`: `slice_type :: fn.syntax("[", "]", t: .type) -> type { ... }` and so on.
- Element access comes from the mode of the place holding the view: `xs: []T` (in) reads, `xs: inout []T` writes. There is no
  separate mutable slice type. `xs[i]` is bounds-checked and returns a place (a projection); `get_unchecked` is `@unsafe`.
- An array or growable array converts to a slice at a call argument (a borrow for the call; `a[..]` is the explicit form).
  `a[1..3]`, `a[2..]` and `a[..]` are sub-slices, projections of `a`. The range forms are in section 32.
- A live slice keeps its owner borrowed, so `a.push(x)` while a slice of `a` is used later is an error, which gives what a
  lifetime checker gives from one rule. `split_at(xs: inout []T, i: u64) -> (inout []T, inout []T)` returns two disjoint views and
  is a safe stdlib function with a small `unsafe` block inside.
- IR: `[N]T` is the `array` type, `[]T` is the library struct `{ptr, len}` with a `{borrow}` or `{mut}` view, and `[..]T`
  an owning struct whose buffer is `{own}`.

### Containers written in the language (a sketch)

```text
Array :: fn($T: type) -> type { return struct { ptr: *T, len: u64, cap: u64 } }        // owns its buffer: not @copy

extend Array($T) {
    push :: fn(self: inout Self, x: move T) {
        self.reserve(1)
        unsafe { self.ptr.add(self.len).write(x) }                  // x moves into the slot
        self.len += 1
    }
    index :: fn(self, i: u64) -> in T { assert(i < self.len, "index out of bounds"); return unsafe { *self.ptr.add(i) } }
    as_slice :: fn(self) -> in []T { return unsafe { Slice(self.ptr, self.len) } }
}
extend Array($T) {
    @drop
    drop :: fn(self: move Self) {
        for i in 0..self.len { _ = unsafe { self.ptr.add(i).read() } }        // moving out then letting go drops the element
        if self.cap > 0 { unsafe { free(self.ptr) } }
    }
}

Box :: fn($T: type) -> type { return @pinned struct { ptr: *T } }                // one owned heap value
extend Box($T) {
    new :: fn(x: move T) -> Self { p := unsafe { alloc(T, 1) }; unsafe { p.write(x) }; return Self { ptr: p } }
    @deref deref :: fn(self) -> inout Target { return unsafe { *self.ptr } }       // auto-deref is opt-in
    into_inner :: fn(self: move Self) -> T { v := unsafe { self.ptr.read() }; unsafe { free(self.ptr) }; forget(self); return v }
}
extend Box($T) { @drop drop :: fn(self: move Self) { _ = unsafe { self.ptr.read() }; unsafe { free(self.ptr) } } }

Handle :: fn($T: type) -> type { return @copy struct { index: u32, gen: u32 } }   // plain data: no pointer
Slot   :: fn($T: type) -> type { return struct { gen: u32, value: ?T } }
Pool   :: fn($T: type) -> type { return struct { slots: [..]Slot(T), free: [..]u32 } }
extend Pool($T) {
    insert :: fn(self: inout Self, x: move T) -> Handle(T) { ... }
    get    :: fn(self, h: Handle(T)) -> ?in T { ... }         // a stale handle is `none`, never undefined behavior
    remove :: fn(self: inout Self, h: Handle(T)) -> ?T { ... }
}
```
- Unsafe is confined to a handful of one-line blocks, each tied to an invariant (`len <= cap`, slots below `len` are
  initialized). `Handle` holds no pointer, so a stored handle can't dangle in memory, only go stale, and the generation
  detects that; trees and graphs are `Handle` links in a `Pool`.
- Needs from the language: raw memory in `std.mem` over `fn.ir` (`alloc`, `realloc`, `free`: the VM tracks every block),
  raw pointer methods `add`, `read`, `write` (all unsafe), `forget` (consumed without a drop), `dangling(T)`.
- **Drop** is a function marked `@drop`, so its name is free (`close`, `release`, `deinit`):
  ```text
  extend File {
      @drop
      close :: fn(self: move File) { sys_close(self.fd) }
  }
  ```
  One per type; the signature is `fn(self: move T)` with no other parameter; it is declared in the type's own module (or package), so no other
  module can give a type a destructor. At the end of the function `self` is not dropped again: its fields are, one by one, except those moved
  out (the type's code first, then its fields). Calling it (`f.close()`) is an ordinary early drop: it consumes `f`, so the scope end doesn't drop it.
- **Drop glue.** For every type the compiler builds a glue function: the `@drop` function if there is one, then the fields (with their glue). A
  type with no `@drop` and trivial fields has none. At the last use of an owner that was not moved the compiler calls the glue, with the context of
  the owner's provenance (below). The record's `Header` has a `drop` slot pointing at the glue (null when there is none): `Any` and containers
  drop values through it. `drop(x)` calls the glue of any value, for generic code that doesn't know the function's name.
- **`Drop` and `needs_drop`.** The trait `Drop :: fn.trait(r: Requires($T)) { r.has_drop() }` (section 20) holds when `T` has its own `@drop`;
  `needs_drop(T)` (a comptime function, not a trait) holds when dropping a `T` does anything, its own `@drop` or a field's, so a container skips
  the loop over its elements with `#if needs_drop(T)`. A type can't be both `@copy` and `Drop`.

### Allocators and provenance

No owning value stores its allocator. The compiler knows, statically, which context allocator made each owner (its *provenance*) and drops
it through that one.

- **Provenance.** When an owning value (`Any`, `[..]T`, `Map`, any type that allocates) is created, its provenance is the innermost scope that
  set the context allocator at that point, or the function's incoming context when nothing in the function set it. It is inferred and never
  written (as in Hylo). An allocator is a resource owned by a scope (`a := Arena.new()`); the context holds a borrow of it, and
  `with allocator = &a { ... }` (spelling open) borrows `a` for that scope. The global heap is immortal.
- **Drop.** At the end of an owner's scope the compiler calls its `drop` with the context of its provenance, so a `drop` frees through
  `context.allocator` and that is the allocator that made the block, whatever the context is where the owner goes out of scope. The context is a
  struct in the frame of the scope that set it (the `dark` convention), and that frame is alive, because:
- **An owner can't outlive its provenance.** Keeping it past the scope that set its allocator is an error that names the line and offers the
  fixes (drop it there, or clone it into an allocator that lives longer). An owner stored inside another owner has the same provenance, since a
  container frees its elements; mixing is an error that suggests `clone`, which allocates through the current context. A container grows and
  frees through its provenance allocator, so it needs no stored allocator either.
- **The contract at a call.** An owner that crosses a call (a result, an argument by `move` or `inout`) has the callee's incoming context as its
  provenance. It is the same for every function, so it composes through any depth of calls and needs no body: each function is checked once,
  against its own body and its callees' signatures. A function returns only owners of its incoming context (one made inside its own `with`
  can't be returned), and passing an outer owner by `move` or `inout` to a call made inside an inner `with` is an error, unless the parameter
  says otherwise (`from(.caller)`, below). Function pointers, `dyn` calls and trait methods follow the same contract.
- **The prototype carries it.** The defaults below come from the signature (types and modes), never from the body. After desugaring the
  prototype is written with them explicitly (`box :: fn(x: move $T) -> Any from(.ctx)`); that is what goes into the module interface, what tools
  show, and what becomes the IR ownership attribute on the result. The body is checked against it: it can't change it. The one fact taken from
  the body is whether the function uses the context (the calling convention). Were `from` taken from the body, editing a body would silently
  change what every caller may do with the result.
- **`from`.** A result or a parameter may name its provenance or its source: `from(.ctx)` (the incoming context), `from(x)` (a parameter),
  `from(.static)` (immortal), and on a parameter `from(.caller)`. The defaults make it rare: an owning result is `from(.ctx)` and a view is from
  its single source (section 26, returned views).
  ```text
  box   :: fn(x: move $T) -> Any                                // from(.ctx): not written
  first :: fn(xs: in [..]$T) -> in T                            // from(xs): a view, not written
  make  :: fn() -> Config from(.static)                          // immortal: can be stored in a global
  fill  :: fn(list: inout [..]i32 from(.caller)) { ... }         // the caller passes `list`'s context as a hidden argument
  ```
  `from(.caller)` is what makes `with allocator = temp { fill(&list) }` legal: the caller passes a pointer to the context of `list`'s provenance as
  a hidden extra argument, and `fill` grows `list` through it. A provenance annotation is only ever one more hidden context pointer.
  The argument of `from` is a value of a library type, not attribute syntax: `@name` is a property of a declaration (section 3), and a
  provenance is a value. The variants are written with a leading `.` (inferred from the expected type), so they never collide with a parameter
  name (`from(ctx)` names a parameter called `ctx`); completion and hover list them, and a wrong name is an error at the token.
  ```text
  Provenance :: enum {
      ctx,            // the incoming context
      static,         // immortal
      caller,         // on a parameter: the caller's context, passed as a hidden argument
      param(Ident),   // a parameter, written as its bare name: `from(xs)`
  }
  ```
- **Allocation always goes through the context.** There is no allocator parameter on library functions (`box`, `push`, `insert`): to use another
  allocator, set it for a scope (`with allocator = &arena { ... }`).
- **Globals and threads** have no scope, so what they hold must be `from(.static)`: made in a scope whose allocator is immortal, such as
  `with allocator = heap { config = load() }`, where a `with` of an immortal allocator gives its values `.static` provenance. Moving an owner to
  another thread needs the same, until threads are designed.
- **External functions.** A `dark` function from another unit or a precompiled module was checked against the contract when it was compiled; its
  interface records its signature and whether it uses the context. The IR may carry the provenance as an ownership attribute, so an imported
  module is re-verified (`verify-ownership`) and not trusted. A C function (`cc = "c"`) never receives the context, and an owning type in its
  signature is an error: C returns raw pointers, and taking ownership is explicit and `@unsafe`, inside a `with` of the allocator that made the block (`with allocator =
  libc_malloc { a := unsafe { Any.adopt(p, T) } }`). A hand-written declaration of a `dark` function without a module interface is `@unsafe` (a promise that it obeys the contract)
  and states `@usesContext` when it takes the context; everywhere else that fact is inferred, and an attribute that a visible body contradicts is an error.
- **What is not tracked:** raw pointers, `@unsafe` code and C, where the discipline is the programmer's.

## 27. Unsafe and pointers

Status: the block and function forms are decided; the rest is *proposed*.

- **Raw pointers** `*T` (non-null) and `?*T` (nullable, with a null niche, so C-compatible) are library types over
  `!llvm.ptr`; `*T` in a type position is sugar for `Ptr(T)`. `ptr_of(x)` makes one from a place; `r as *T` converts. They
  carry no ownership. `*p` is a prefix operator whose result is an `inout` view, so `*p = v` works; pointer arithmetic is
  `fn.op` overloads on `Ptr`. `&x` is only the call-site marker for mutable arguments (section 26), never a reference or an address, and it stays the bitwise operator elsewhere.
- **What needs `unsafe`**: dereference (also `p.x` through a pointer, `p[i]`, `load`, `store`), arithmetic that can leave the
  object (`p + n`, `from_addr`; the wrapping forms and `addr()` are safe), calling an `@unsafe` function or an `extern`
  function, reinterpretation to a type with invalid values or reading a variant the tag doesn't name, unchecked operations
  (`unchecked_add`, `assume`, `unreachable`), moving a pinned type and forging a view's source. Creating a pointer,
  comparing, `is_null` and casts between pointer types are safe.
- **Forms.** `unsafe { ... }` is a compiler-known block. `@unsafe` on a function makes callers write a block; the **body of
  an `@unsafe` function is not unsafe by itself** (each operation sits in its own block, so a search for `unsafe {` is an
  audit). `fn.ir`, `#ir` and `asm.block` are unsafe contexts by themselves; a safe function may wrap them and the author
  vouches for the interface.
- **Auto-deref.** Member access and calls look through pointers: for `x.f` the walk is the type of `x`, then the pointee,
  up to 8 steps; at each step own members first, then functions whose first parameter accepts that step. Only inside
  `unsafe` for a raw pointer (outside it, a deref is an error). Not for `?*T` (unwrap first), operators, assignment to the
  pointer, or ordinary arguments. A pointer's own methods come first (`p.add(n)`); `(*p).add` reaches the pointee's.
  Smart pointers opt in with `@deref` on a function whose result takes the receiver's mode.
- **Checked while it runs in the VM.** Unsafe code run at compile time or in a debug run goes through the VM's memory
  checks (bounds, use after free, uninitialized reads, leak reports with stacks); unsafe means "not proved", not "never
  caught".
- **Undefined behavior** (a short list, because the IR passes hints to LLVM): data races, dereferencing an invalid or
  misaligned pointer, two live exclusive accesses reached through raw pointers (violating `inout`, which exports
  `noalias`), an invalid value, reaching `unreachable`, and an unchecked operation that violates its stated condition.
- **Safety contracts** that structure can't establish (`Zeroable`, "safe to share across threads") are `@explicit @unsafe`
  traits: declared by the type's author with `extend T: Trait { }`, never derived structurally.
- **Tooling and policy**: an unsafe report per package; the build script can forbid language `unsafe` in an external package
  (`w.forbid_unsafe(pkg)`). The permission capability that gates asm and ffi at compile time is renamed `native` (section 23)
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
- A marked type reaches runtime code or an IR signature (names the chain).
- An inline-IR snippet defines a name that clashes with a visible variable.
- Generics: a second `$T` for a bound name; a binder with the same name as a parameter; a binder that can't be
  inferred (names the three fixes); a conflict between named, argument and expected-type sources; a trait used as a
  field type; `.Type` on a call or a non-path; `Type` or `Info` declared as a member name (write `r#Type`); a mixed trait and type `|` or `&`.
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
  in owned data; moving or copying a `@pinned` type; `@copy` together with `Drop`; a missing `&` or `move` marker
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

Hoisting (a definition visible above itself) and a pre-pass that collects all syntax first (item extents need the
grammar, so it would parse twice); `use` lines first; a recursive-descent parser (cannot pause); stackful coroutines
(a dependency); the DIL event-log builder for the new tree; a separate AST; self-referencing forms in v1.

Imports: a manifest file and a per-package `package.dark` (folder scan with build-script roots instead); one module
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

Spelling: the attributes `@transparent`, `@packed`, `@reorder` and `@repr(...)` (representation is written in parentheses
after the keyword: `struct(transparent)`, `enum(c, u8)`); a niche word, whether `enum(niche)`, `@niche` or an IR `struct(niche)` (an optional uses a free
bit pattern of its payload automatically, section 5), and an explicit set of excluded values (`{0}`, `Without`: ranges only); an implicit `builtin` (`builtin :: use @compiler(builtin)`).
Ownership and pointers: the keywords `inout x` and `out x` as call-site markers (`&x`), and modes in front of the parameter name
(`inout x: T`; they are in front of the type); first-class references (`&T`, `&inout T`) with lifetimes, elision and `from` clauses (replaced by modes,
projections and contagious view types; the provenance `from(...)` of section 26 is a different thing and is kept); `own` as the mode word (`move`); `&x` as
raw address-of (`ptr_of`); `.*` and postfix `^` as the deref (`*p`); auto-deref of raw pointers outside `unsafe`; a
separate mutable slice type; the permission capability named `unsafe` (`native`).
Traits: nominal-only traits and structural-only traits (the hybrid: structural satisfaction, the optional `extend T: Trait`
declaration, `@explicit` where it must be declared); linking operators to traits (`trait:` on `@operator`); a trait record
at run time and any trait question on an `Any` (skipped for now).

Layout: `struct<tag, union>` as the default enum layout (compact is the default, `enum(c)` asks for C); bit-packing a
record that holds self-relative pointers (a packed field has no address).

Traits: separate declarative and predicate tiers (one builder body with Check and Collect modes instead); a chained
builder with `.end()`; `impl` conformance. Dynamic dispatch: a vtable pointer inside the object (a fat pointer instead);
`a: Trait` as a field type. Numbers: a separate `Simd` wrapper type (the lane count is a parameter of the integer types);
`vector<1xT>` for a scalar (the lane count 1 is the scalar); a width limit for vectors of wide integers (the VM and the
JIT agree on them); `is_app`-style name tests (constructor and arguments in the type info).

Native plugins and `dlopen`; generated Rust for the matcher; `macro`, `infix`, `prefix` and `elab` as separate forms;
`$name:kind` captures and `$(...)*` repetition; `__builtin_` names; implicit modules, the prelude, `no_implicit`,
`pub(global)` and an allowed list; the `form` and `shape` keywords; `fn.private` as a flavour; the flags group in
parentheses (`fn(private)(...)`) and the lookahead rule it needed; `@define`; `@Path` after names and type-level
`@Parser`; `mirror(...)`, layout-identical mirrors and by-name default mapping; `fn.extern`; recursive or pointer-based
`Kind`; `list(...)` and `Set` in the model; `|` and `?` as item-position syntax (now `.one_of`, `.opt`); operator
overloading in v1.

Enums: two variants with one value (the second name is an alias, a constant); `= X` on a variant with a payload (a payload enum's tags
are the compiler's); `as` from an integer to an enum (it can fail: `E.from(n)`); `enum(T, flags)` as a representation word (a library function instead, section 40); PascalCase
variants (Swift's lowerCamelCase).

Compile-time code: `@f` for user transforms (`@` is the compiler's); a separate `Decl` view of a declaration (type information is the
description); editing a declaration or a function body in place (a new value is built instead); `@ident(x)` (the backtick and `Ident.make`);
unhygienic quotes by default; level syntax for nested quotes; a prefix `#f` (it would compete with forms) and a trailing `with f` or `|> f`.

## 30. Open

1. The name of the marker attribute (*marked* above): `meta`, `host`, `ephemeral` or other.
2. Imports (decided in sections 6 and 15; open parts): the spelling of the explicit syntax import (`use.syntax`) and
   of the build-script grant (`w.trust_syntax`); the entry file name (`module.dk`); whether forms are exported per
   package or per module (so what a stdlib `use std.control` activates); the root and lock APIs (`add_root`,
   `lock`); `Source :: struct { name: String, text: String }` in the stdlib. The `@paste` name and its modes
   (`.module`, `.code`, `.string`, `.bytes`) are kept.
3. The home of `int(N)` and the `allow(...)` spelling in flavours (generics spelling is decided in section 19; the
   standalone comptime value parameter `$N: UInt` is a placeholder).
4. The real name of the inline-IR result terminator (`yield`).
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
14. Trust (section 23): whether "global" means forms active in every file with no `use` (written that way, pending
    confirmation); the spelling of the explicit syntax import and the grant API; the contained-boundary attribute for
    `.all` packages; the stdlib's default grant.
15. Receiver modes (own, borrow, mut) for `self` and for UFCS calls, with the ownership design; a lexer test for
    `4.add(1)`.
16. Trait details: the registration method names (`method`, `function`, `field`, `assoc_type`, `op`, `extends`,
    `require`), the shape of the `Requires`/`Trait` value, and whether `extend` may add associated constants to a type
    from a foreign package without limits.
17. Dynamic dispatch (section 20): the `static: true` opt-out spelling, multi-trait upcasting (not in v1), the owning box
    (with the ownership design), and the struct-from-fields primitive the compiler tree needs for `VTable(Tr)`.
18. Numbers (section 24): everything marked *proposed* (overflow rules, division and shifts, conversions, literals,
    `usize` over `index`), the comptime-default rule for value parameters, and the spelling of `@type_info`.
19. Type information (section 25): the encoding of `extra`, the `match` pattern syntax over a place, the first slice of
    tags, the `type.if` shape queries, the blob builder and its `.dilm` facts, run-time trait checks on an `Any` (skipped
    for now; downcast is by identity), and the attribute that leaves a type out of runtime info.
20. Ownership and modes (section 26): the call-site marker rules (explicit `move x` for named values; `&x` marks both `inout` and
    `out` arguments, decided), the exact single-source rule for returned views, closures and their captures, `@copy` checking, range
    spelling (decided in section 32: `..`, `..=`), the implicit array-to-slice conversion at call arguments, and the library
    primitives (`alloc`, `realloc`, `free`, `read`, `write`, `forget`, `dangling`).
21. Unsafe and pointers (section 27): the set of unsafe operations, whether `@unsafe` bodies stay non-unsafe contexts, the
    prefix-run splitting and postfix-before-`.` rules, `@deref`, and the `native` rename with `forbid_unsafe`.
22. Traits (section 20): the `extend T: Trait` declaration and `@explicit`, `provide` and the `Name :: trait(T) { ... }` sugar, `r.has_drop()`
    against a general `r.marked(.drop, signature)` for any attribute-marked function, the spellings of the registration methods, and `x.(field)` for comptime field
    access in generated code.
23. Ranges (section 24): whether `within` on a restricted type that is not one run is an error or a fallback to the base; the checked
    constructor's name (`new`, `try_from`); whether the VM asserts the range at construction in every build or only in debug; the library
    overloads that keep a range through an operator; the comptime `niche_of(T)` and where it lives (the type information, a bit in
    `IntExtra`, and `RangeEntry` for an integer).
24. Closures (Swift and Kotlin style, discussed and parked): the `->` separator, the implicit `it` for one parameter, local-only `return`,
    and the capture rules (borrow by default, `move` to escape). The rule that a trailing closure is not taken in a condition
    (like the struct-literal rule of section 31) comes with it.
25. `if` (section 31): the exact-match wrapping rule for an expected `?T`, and the spelling of the builtin node names.
26. Ranges (section 32): whether `step` is signed (a negative step reverses) or `rev()` is the only way back; the names of the iterator
    methods (`step`, `rev`, `take`).
27. Arrays and tensors (section 33): the dynamic-dimension marker (`-1` in `[]isize`, or `none` in `[]?usize`); whether the sugar splits by the
    number of dimensions (one is an array, two or more a tensor); the type sugar only in a type position; the empty literals (`[]`, `[:]`);
    `m[k]` on a missing key and the default hasher of `Map` (decided in section 33: `[K: V]` for `Map(K, V)`, insertion order; open: whether the matcher shares non-literal prefixes); the rank of a
    view (`[,]T`); `[3][4]T` against `[3, 4]T`.
28. Variadics (section 34): the spread (`...xs`) written always, the shape of `Any`, the static pack (`...args: $Ts`) and its limits (one pack,
    last), `for` over a pack unrolling, `Tuple(...Ts)`.
29. Constraints (section 35): `require(cond, msg)` and what a message may be (an `f"..."` string at compile time), the tie-break between
    specializations (structure first, then a holding `where` over none, two holding is an error), and the failure listing.
30. Vectors (section 36): whether `Lanes` is a named type or a plain `UInt`; the tile type for two-dimensional scalable vectors (SME);
    the strict sizeless rule for scalable vectors; whether the compiler infers streaming mode or an attribute sets it.
31. `match` (section 37): the type pattern for union and `Any` values (`T as name`, or an `is`-style form); `using #match` for declarations; a `#match` with a run-time guard.
32. Names (sections 2 and 19): whether the camelCase rule for fields, methods, functions and variants (and PascalCase for types) is a lint or an error; raw
    strings `r#"..."#`, if any, against the raw identifier `r#name`.
33. Provenance (section 26): the spelling of `with allocator = ... { }`; the type record's `drop` slot that `Any.drop` needs (and `clone`);
    re-verifying provenance from the IR of an imported module; threads.
34. Loops (section 38): whether a dependence `for.parallel` can't rule out is an error or a warning; the order of a
    float `reduce`; the label as an entry form (a label starts with a name, and an entry form starts with a token).
35. Compile-time code (section 40): how a function that both replaces and adds returns its two results (a pair or a struct); what a `where`
    rejection looks like at the `#[`; whether `Code(.expr)` also carries the value type (`Code(.expr, T)`, checked when the quote is built); the
    positions that accept an insertion (items, statements, expressions, types, patterns, members); where expansion sits in the scheduler
    (section 17) and the single-pass rule (section 16), what it may depend on, and caching; file access, determinism and fuel (section 23); the
    generated-file layout.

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
- A struct literal can't stand bare at the top level of a condition (`{` would begin its body). Parenthesize it: `if p == (Point{ x = 1 }) { }`.
  A trailing closure is subject to the same rule (section 30).
- The condition is `bool`. There is no truthiness: `if n` and `if ptr` are errors (write `n != 0`, `ptr != null`).
- `else` takes a block or an expression. `else if` is the `if` form again, reached through `.expr`, so there is no `elif` and no extra form.
- One form is both a statement and an expression. Written in statement position it needs no `;` after its closing brace.

### Value and type

- An `if` is an expression: its value is the value of the chosen block, and a block's value is its last expression. A `;` after the last
  expression discards it and makes the block `()`. A `fn` body takes its value only from `return`; a closure's body is a block whose
  last expression is its value.
- As a value, both branches have the same type, and an `else` is required.
- With no `else`, the type is `()`, and the block must be `()` too (`if c { 5 }` is an error; `if c { 5; }` is fine). This is Rust's rule for
  a statement, and Swift's for a value.
- Where the expected type is `?T` (a declaration, a parameter or a return type), a missing `else` means `none`, and a block of type exactly
  `T` is wrapped in `some`. A block already of type `?T` is not wrapped, and a `never` block stays `never`.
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
  - Not in the other branch, and not through `||` (for `is`), `&&` (for `!is`) or `!`. Using it there is an error that says where it is bound.
- Lowering: `if o is .some(v) { A } else { B }` is `match o { .some(v) => A, _ => B }`, with the branches swapped for `!is`. A `&&` chain
  nests, and the `else` is one shared block (a join point in the IR), not a copy.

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

- `name@` before a loop or a block labels it; `break@name`, `continue@name` and (for a closure, with the closure design) `return@name` leave it.
  The `@` is glued to the name: an `@` directly after an identifier (or after `break`, `continue`, `return`) is a label mark, and an `@` that starts a
  token is an attribute (`@private`).
- `break@name v` leaves a labeled block with the value `v`, and the block's own last expression is one more exit, so all of them have the block's
  type. `break@name`, `continue@name` and `return` have type `never`.
- A label is in scope only inside its construct; an unknown one is an error with a did-you-mean. It is not a value. Leaving a scope by any of these
  runs the drops of what it holds, innermost first.
- Open: whether `return@name` also leaves a plain block (this section says it does not: `return` leaves a function or a closure).

### Forms

```text
@private Else :: fn.syntax(else, e: .one_of(.block, .expr)) { e }          // and the same with .stmt and .item for `#if` at those levels
if_ :: fn.syntax(if, c: .expr, then: .block, e: .opt(Else)) -> expr { builtin.node.if(c, then, e) }
```

The compile-time forms are the same with a leading `"#"` (and `"using", "#"`), one for each category (`expr`, `stmt`, `item`) so that
`else #if` reaches the right one.

### Errors

```text
if n { }                       // expected bool, found i32 (write n != 0)
if c { 5 }                     // `if` without `else` is `()`, the block is i32
if c { 1 } else { "a" }        // the branches differ: i32 and string
if p == Point{ x = 1 } { }     // a struct literal in a condition needs parentheses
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
- Uses: `for i in 0..10`, indexing (`xs[1..4]`, `t[.., 0..4]`), and patterns (`x is 1..=9`, in `match`). `Range(T, lo, hi)` of section 24 (a
  restricted integer) is a different thing with a similar name.

## 33. Arrays, dictionaries and tensors

All of it is sugar that desugars to library structs and functions (the forms are written with `fn.syntax`, section 9). The compiler knows none of
these types except the storage of a fixed array (section 26).

### Types

```text
[N]T       fixed array (N a comptime value)       [3]i32
[]T        slice: a borrowed view                  (section 26)
[..]T      growable array: owns heap memory
[2, 3]T    tensor of those dimensions              [10, 10, 10, 10]i32
[K: V]     dictionary, `Map(K, V)`                 [string: i32]
Tensor :: struct($T: type, $Dims: []isize) { ... }
```

- Array and tensor are separate types. `Tensor($T, $Dims)` takes the shape as a comptime array, so a function over any rank is an ordinary
  generic and needs no variadic pack: `fn(t: Tensor($T, $S)) -> UInt { return S.len() }`. The bracket sugar `[2, 3]T` is `Tensor(T, [2, 3])`.
  A dimension is a number, or the dynamic marker (open, section 30 item 27). A bad shape is rejected where the type is built, by a
  `where` on the struct (section 35).
- `[3][4]T` is an array of arrays, a different type from `[3, 4]T` (the same row-major storage, explicit conversions).
- The type sugar forms are matched by their second token: `]` (a slice), `..` (growable), then an expression. They apply in a type position
  only; elsewhere a type is a call (`Tensor(f32, [2, 3])`), because `[2, 3]` followed by a name would otherwise be read as a literal.
  *(Proposed.)*

### Literals

```text
a := [1, 2, 3]                    // [3]i32 by default
t: [2, 3]f32 = [[1, 2, 3], [4, 5, 6]]   // a nested list: the expected type decides
z: [4, 4]f32 = [0; _]             // repeat, the dimensions taken from the type
o := [1.0; 3, 3]                  // no annotation: the dimensions are given
m := ["a": 1, "b": 2]             // entries with `key: value`; `[:]` is the empty map
```

- A list literal is one form, `"[", entries, "]"`, where an entry is an expression with an optional `: expression`. The compiler needs all
  entries to have a colon or none. The expected type picks the container, and the elements go to a hook of that type (`from_elements`,
  `from_pairs`; section 30 item 5). Every container, the library's and the user's, gets literals through the same hook.
- Repeat is `[value; dims]`, where each dimension is an expression or `_`, which takes it from the expected type. `_` with no expected type is
  an error that says so, and a dynamic dimension can't be inferred (write the size).
- `[]` with no expected type is an error (the element type is unknown).

### Dictionaries

- The type is `[K: V]`, the sugar for the library type `Map(K, V)` (Swift's spelling; it mirrors the literal, `[string: i32]` and `["a": 1]`).
  Its literal is the list literal above, so `m: [string: i32] = ["a": 1]` and `e: [string: i32] = [:]`. The array and tensor types keep the
  prefix form (`[N]T`, `[]T`, `[..]T`, `[2, 3]T`).
- `[K: V]` and `[N]T` both begin `"[", .expr`, and the next token decides: `:` for a dictionary, `]` for an array. The matcher must therefore share a
  prefix of non-literal items between forms (section 13), or the two are one form, `"[", a: .expr, v: .opt(Colon), "]", t: .opt(.type)`, with a
  check afterwards. Like the other type sugar it applies in a type position only. Without an annotation the key and value types come from
  unifying the entries. A duplicate constant key in a literal is a compile-time error.
- `Map` iterates in insertion order, so a result never depends on the run (builds are cached and the compiler runs maps at compile time).
  `HashMap` is the unordered one with no promise about order, and `SortedMap` iterates by key. A key type must be hashable and equal-comparable,
  stated as a `where` on the type (section 35).
- Open: reading a missing key (`m[k]` stopping or giving `?V`) and the default hasher, to be settled after the syntax (section 30 item 27).

### Indexing

- One postfix form, a comma list of expressions: `a[i]`, `t[i, j]`, `t[.., 0..4]`. The library type of the receiver decides what each
  entry means. An integer drops that dimension and a range keeps it; missing trailing dimensions are `..`. A slice is a view (a borrow of
  the receiver), and `.copy()` makes an owned value. Out of range stops the program.
- A trailing comma is allowed and means nothing. An empty slot (`t[, 0..4]`) is an error: write `..`.

```text
img: [480, 640, 3]u8 = load(path)
img[100..200, 50..150, 0]          // a [100, 100]u8 crop of the red channel
img[(..).rev(), .., ..]            // flipped vertically
n := read_count()
buf: [?, 3]f32 = [0; n, 3]         // the first dimension chosen at run time
```

## 34. Variadics

One marker, `...`, in a parameter list, and a call site spread.

```text
print  :: fn(fmt: in String, ...args: $Ts) { #for a in args { ... } }   // static pack: a tuple, one type per argument
printf :: fn(fmt: in String, ...args: Any) { for a in args { ... } }   // `args` is `[]Any`: one function
sum    :: fn(...xs: i32) -> i32 { total := 0; for x in xs { total += x }; return total }   // `xs` is `[]i32`
```

- `...args: T` with a concrete `T` is `args: []T` and nothing else; at the call each extra argument converts to `T`. `...args: Any` is
  `args: []Any`: each argument becomes a view, `Any { type, data }` (a pointer to its record and to the value, section 25), the views are put in a
  temporary array for the call, and the arguments are borrowed (`in`); nothing is allocated. The function is compiled once, however it is called. A call with no extra arguments passes an empty slice.
- `...args: $Ts` is a static pack: `Ts` is a comptime array of types, `args` is the tuple of those types, and the function is
  instantiated per call shape. Use it where each element must be checked or its type kept (forwarding, tuples), not for formatting.
- `#for` over a tuple or a pack is unrolled at compile time (section 38); `break`, `continue` and labels work, the index is a comptime value,
  and the body is checked once per element, which is why it is written with `#` (each copy has its own type, as the arms of `#match`).
- A pack parameter is the last one, and there is one of them. A spread, `f(...xs)`, passes an array, a slice or (for a static pack) a tuple as
  separate arguments; without it `xs` is one argument. `Tuple(...Ts)` builds the tuple type back. *(Proposed.)*

## 35. Constraints and specialization

`where` after the result type holds comptime conditions over the binders (section 19). It takes one of three forms:

```text
transpose :: fn(t: Tensor($T, $S)) -> Tensor(T, S.reversed()) where S.len() == 2 { ... }       // an expression
transpose :: fn(t: Tensor($T, $S)) -> Tensor(T, S.reversed()) where S.len() == 2, Numeric(T) { ... }   // a list: all must hold
reshape :: fn(t: Tensor($T, $A), $B: []isize) -> Tensor(T, B)
where {
    n := product(A)
    require(n == product(B), f"cannot reshape {A} ({n} elements) to {B}")
} { ... }                                                                                        // a block
Tensor :: struct($T: type, $Dims: []isize) where { ... } { ... }                                   // on a type too
```

- A `where` block runs at compile time with the binders and comptime values only. It succeeds if it reaches the end (or its last expression is
  `true`). A list is a block of conditions that names the one that failed. In `where S.len() == 2 { body }` the `{` after the clause is the
  body: as for an `if` condition, a clause is not a bare struct literal and does not take a trailing closure.
- Specialization is an overload set whose candidates differ in `where`: filter by the signature, then by `where`, and take the one left.
  If none is left the error lists every candidate with the condition that failed and its value ("needs `S.len() == 2`, it is 3").
  The tie-break is open (section 30 item 29): the proposal is a more specific signature first, then a holding `where` over none, and two
  holding `where`s are an error at the call.
- `require(cond, msg)` inside a `where` block rejects the candidate with `msg` (a soft failure, not a compile error). Its details are
  open (section 30 item 29).


## 36. Vectors (`Simd`)

A SIMD vector is a library type over the IR's `vector<NxT>` (fixed) and `vector<[N]xT>` (scalable: N times the hardware's `vscale`, SVE and
SME). It has no bracket sugar, because brackets belong to arrays and tensors. Nothing is reserved: the scalable case is a parameter.

```text
Simd :: struct($T: type, $Lanes: Lanes = get_target_simd_len(T), $Scalable = false) where {
    require(is_power_of_two(Lanes), "lanes must be a power of two")
    require(Scalable or Lanes <= max_fixed_lanes(T), "too many lanes for this target")
} { ... }

v: Simd(f32)                          // the target's native width, fixed
w: Simd(f32, 8)                       // vector<8xf32>
s: Simd(f32, 4, Scalable = true)      // vector<[4]xf32>: 4 lanes per `vscale`
f32x4 :: Simd(f32, 4)                 // aliases for the usual shapes are ordinary constants of the library
```

- `Lanes` is the number of lanes. For a scalable vector it is the number *per `vscale`*, as in the IR, and the lane count at run time is
  `s.lanes()` (that is, `Lanes` times the hardware multiplier, read by a library function, not a reserved name). A fixed vector with `Lanes = 1` is
  the scalar type, never `vector<1xT>` (section 14); a scalable `[1]` is a real vector.
- The default is always fixed, and it is the native width for the module's target (its baseline features), not for the function that uses it: an
  attribute such as `@target_feature` on one function does not change it, and a type that depends on it makes a precompiled module target-specific.
  A scalable vector is always written. Otherwise `Simd(f32)` would be sizeless on an SVE target and sized on x86, and a struct holding one would compile on
  one and fail on the other.
- Lane-wise arithmetic uses the ordinary operators and comparison uses `.==`, `.<` and the rest (section 22). A comparison gives `Simd(T, Lanes, Scalable).Mask`,
  an associated type with the same parameters.
- `Simd.splat(x)` and `Simd.iota()` (the IR's `stepvector`) make a vector. A list literal is for fixed vectors only (a scalable one has no known length).
  Loops over a scalable vector use a mask (`Mask.while_lt(i, n)`, the IR's `get.active.lane.mask`).

### Scalable vectors have no size

- A scalable vector's size is not a compile-time constant, so it can be a local, a parameter, a result, and it can be loaded from and stored to memory through a
  pointer. It can't be a struct field or an array element. The error names the chain, as for the marked types (section 4). *(Proposed; the strict rule can be relaxed.)*
- The VM and the JIT run it at the machine's `vscale` (`DARK_VSCALE` overrides it). On a target where scalable vectors are SME's streaming mode, the JIT
  marks each function that has one so it switches mode itself. The front end infers that from the types in the function.
- Type information (section 25): `IntInfo`, `FloatInfo` and `MaskInfo` carry `lanes`, and need one more bit, "scalable".
- A two-dimensional scalable vector (an SME tile, `vector<[4]x[4]xf32>`) is a separate library type, `Tile($T, $Rows, $Cols)`, with its own operations
  (outer product, tile loads). *(Proposed.)*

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

- An arm is `pattern [if guard] => expression-or-block`, and arms are separated by commas. After an arm that ends in `}` the comma is optional (the
  same inference as the `;` after a block-like statement). A trailing comma is allowed.
- The value of the `match` is the value of the chosen arm, so all arms have one type. A `never` arm (`return`, `break`) is ignored in the join, and
  the expected-type rule for `?T` of section 31 applies. A scrutinee that is a place is matched by reference (section 4). `match x {` follows the
  `if` condition rule: `x` is not a bare struct literal and does not take a trailing closure.
- Patterns: `_`, a binder, a literal or a constant, a range (`1..=9`), a variant (`.some(v)`), a struct (`Point{ x = 0, y }`), a tuple, an
  or-pattern `a | b` (each alternative binds the same names with the same types), nested. The binding rules are those of `is` (section 31). Binding
  modes (borrow, `move`, `inout`) are the parked pattern-matching question.
- Exhaustive: a value not covered is a compile-time error that names it. The catch-all is `_`. An integer is covered by its range (a restricted
  `Range(u8, 0, 99)` needs no `_` once `0..=99` is covered). An arm that can never match is a warning.

```text
area :: fn(s: in Shape) -> f32 {
    return match s {
        .circle(r)  => 3.14159 * r * r,
        .rect(w, h) => w * h,
        .point      => 0,
    }
}
```

### Compile-time `#match`

`#match` is to `match` what `#if` is to `if` (section 31): the scrutinee is a compile-time value, only the chosen arm is checked and compiled, and
the arms may have different types, so the result (a value or a type) depends on the scrutinee. A plain `match` can't do that, because its arms must
agree and are all checked. That is why the keyword is written.

```text
describe :: fn($T: type) -> String {
    return #match T.Info {
        .int(i)    => f"integer, {i.bits} bits",      // `i` is an IntInfo only in this arm
        .float(f)  => "float",
        .record(r) => f"struct with {r.members.len} fields",
        _          => "other",
    }
}

Wide :: fn($T: type) -> type { return #match T.Info { .int(_) => i64, .float(_) => f64, _ => T } }
```

- The scrutinee must be comptime-known: a `::` constant, a binder, `T.Info`, or an expression of those. A run-time variable is an error, even
  if the optimizer could fold it. The patterns are checked for exhaustiveness in every arm, but only the chosen arm's body is checked and compiled;
  an unchosen arm must parse and its names are not resolved. The type of the `#match` is the type of the chosen arm.
- A guard in a `#match` must be comptime too (`.int(i) if i.bits > 32`).
- It is a form, `fn.syntax(#, .glued, match, s: .expr, "{", arms: .many(Arm, ","), "}") -> expr`, sharing the arm patterns with `match`.
- Tools mark the arms that were not chosen (greyed, "not selected at compile time").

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
  `break` of a loop gives a value or none does. A `for` with a header or a `while` can also run out, so as a value it is `?T`: `break v` gives `.some(v)` and running out gives `.none`, the rule that `if` without
  `else` follows for an expected `?T` (section 31). There is no loop `else` (Python's `for ... else` reads as "if empty"); a fallback is a method on
  the optional or a `match`:
  ```text
  first_neg: ?i32 = for x in xs { if x < 0 { break x } }
  n := (for x in xs { if x < 0 { break x } }).or(0)
  ```
- **Labels**, as decided in section 31: `outer@ for ... { break@outer }`, `continue@outer`, `break@outer v`.
- **`#for`** runs at compile time over a tuple, a pack (section 34) or a comptime array (`#for f in T.Info.members`), one copy of the body per
  element, each checked with its own type: `#` for the reason it is on `#if` and `#match`.
- **Desugaring.** `for x in xs { body }` is
  ```text
  it := xs.iter()                                   // `inout x`: iter_mut(); `move x`: into_iter()
  for { match it.next() { .some(x) => body, .none => break } }
  ```
  `next` returns `?in T`, `?inout T` or `?T`, so the binder's mode picks the method. A product nests the loops.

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
  outer variable is an error that suggests `for.reduce`. There are no OpenMP-style clauses.
- `for.reduce` (a part of `for.parallel`, section 3) takes a block or one statement and is valid only inside a `for.parallel` body, including the
  blocks and sequential loops nested in it, not in a closure or an inner `for.parallel`. Every write to an outer variable inside it is a reduction:
  each worker keeps its own copy, initialized to the operation's identity (0 for `+`, the largest value for `min`), and the copies are combined
  at the end. A target has one operation across the loop, the operation is associative, and the target can't be read anywhere in the loop (its
  value in the middle of a parallel loop means nothing). An indexed target is an array reduction (`for.reduce hist[b] += 1`). It is not a
  critical section: nothing in it runs one worker at a time and nothing takes a lock. A dependence the compiler can't rule out (a write not indexed by the
  loop variables, a call with unknown effects) is an error that names it. The order of a float `reduce` is unspecified (it may be a tree), so the
  last bits can differ from a sequential sum.
- It lowers to `affine.parallel` or `scf.parallel`, then vectorizes, maps to `linalg` where it can, and to a GPU kernel when targeted.
- A plain `for` is optimized too, but only in ways that keep its written order: it is never reordered across a float reduction or a visible effect.
  `for.parallel` is the permission, and the error when it can't be given. Attributes still apply: `@unroll(4) for.parallel ...`.

## 39. Enums

An enum is a tagged type: a value is exactly one of its variants. `union` is C's untagged overlay (section 4) and is never matched. The syntax is
Rust's, the names are Swift's (lowerCamelCase variants, section 2), and the layout is that of section 4.

```text
Color :: enum { red, green, blue }                 // unit variants; tags 0, 1, 2

Shape :: enum {
    circle(f32),                                   // a tuple payload: one or more types
    rect(f32, f32),
    poly { points: [..]Point, closed: bool },      // a struct payload: named fields
    empty,
}

Optional :: fn($T: type) -> type { return enum { none, some(T) } }   // generic, like any type
```

- **Variants.** A unit variant (`red`), a tuple payload (`circle(f32)`) or a struct payload (`poly { points: [..]Point, closed: bool }`).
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
- **Layout** is section 4: compact by default (the tag first in every variant), `enum(u8)` names the tag type, `enum(c)` is C's
  `struct<tag, union>`. A variant's payload is a real struct, so a `match` on a place binds by reference.

### Explicit values: `name = X`

```text
Errno :: enum(i32) {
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
- Explicit values leave gaps, and `?E` uses the first unused value as its none (section 4), so `?Errno` is still 4 bytes.

### Conversions

```text
n := e as i32                            // the tag; for every enum, payload enums too
xs[Color.green as usize]                 // an enum as an array index
e := Errno.from(n)                       // ?Errno: none for a value that is no variant
e := unsafe { Errno.fromUnchecked(n) }   // a value that is no variant is undefined behaviour
```

- `as` goes from an enum to an integer only. An integer to an enum can fail, so it is `E.from(n) -> ?E`, never `as`.
- Reflection gives the rest (section 25): `Color.Info.variants`, the count, each variant's name and value.

### Open enums: `enum(T, open)`

A closed enum promises that only its listed values exist. That promise fails at a C boundary: a header lists some values, and a newer
library returns another. `open` says that more values may exist than are listed:

```text
// C: enum sig { HUP = 1, INT = 2, KILL = 9 };  a newer libc also returns 15
Signal :: enum(i32, open) { hup = 1, int = 2, kill = 9 }

match s {
    .hup  => ...,
    .int  => ...,
    .kill => ...,
    _     => print(f"signal {s as i32}"),   // required: 15 lands here
}
x := Signal.from(15)                        // Signal, not ?Signal: every i32 is a Signal
```

- A `match` on an open enum needs `_`, even when every listed variant has an arm.
- `from` can't fail. `?Signal` has no free value, so it takes a separate tag.
- It is a representation word (section 3): it changes which bit patterns are valid. It needs a named tag type, since an open enum's values
  are those of its tag.
- A closed enum can't be the type of a C function's result or of a field of a `struct(c)` read from C, since C could hold any value there. Take
  the integer and call `from`, or declare the enum `open`.
- It is also the answer to Swift's library evolution (`@frozen` and `@unknown default`): a library that will add variants exports an open enum,
  so its users already write `_`.

### Flags: a library type function

Flags are not a representation word. `std` builds them from the compiler's primitives (`open`, explicit values, aliases) with a type
function applied by `#[...]` (section 40):

```text
#[flags]
Perm :: enum(u8) {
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

- `flags` takes the written enum as data and returns a new `enum(T, open)` whose variant `i` has the value `1 << i`, plus the methods above
  (section 40 shows it). `Perm` binds to the result; the written enum has no name.
- In the input, a variant's value is its bit position, never a mask: a combination is an alias. The tag type must be unsigned with a bit for
  every flag; when not named it is the smallest that fits.
- The result is open, so bits that no flag names are kept (C sets bits a header may not list). `~` keeps them; `& Perm.all` drops them.
- A `match` compares whole values and always needs `_` (it is open). To test one flag, use `contains`. `?Perm` takes a separate tag.

## 40. Compile-time code: quotes, insertion and `#[...]`

Code can be a value at compile time: built from a quote or a string, inspected through type information, and inserted. A transform of a
declaration (a flags enum, derived methods, a traced function) is an ordinary compile-time function in a library, not a compiler feature. There
is no macro language: the inside of a quote is ordinary code, and `#if`, `#for` and `#match` work in it as everywhere.

```text
#{ ... }       a quote: the code is a value, not run. Its type is Code(C), C a Category (.item, .stmt, .expr, .type, .pat) from where it is used
#( e )         compile time: evaluate `e` now. In a quote it splices the value in; where code is expected and `e` is a Code, the code is inserted
#[f, g]        above a declaration: apply the compile-time functions f, then g, to it
```

### Quotes and insertion

```text
answer :: #(fib(30))                              // a constant computed at compile time

#(bindings("vulkan.xml"))                         // at item level: every declaration the call returns

getter :: fn(name: Ident, T: type) -> Code(.item) {
    return #{ #(name) :: fn(self: in Self) -> #(T) { return self.#(name) } }
}
```

- A quote is parsed where it is written, so a syntax error in it is reported there, before it is used. The code it makes is checked where it is
  inserted, like code written there; an error names both places (the quote's line and the insertion site).
- **Code from a string.** `Code.parse(s, .item)` parses text built at compile time (bindings from an XML or JSON spec), as Jai's `#insert "..."`
  does. A parse error is reported at the call and at the line in the generated file. Quotes are the default; a string is for code whose shape
  only exists at build time. A quote and a string mix: `#{ extend Foo { #(Code.parse(text, .item)) } }`.
- A `Code(.type)` converts to the type it denotes, so a function returning `type` can return a quote.

### Applying a function to a declaration: `#[...]`

`#[f] X :: v` is sugar. The plain spellings stay valid, so the sugar is never the only way:

```text
#[trace, memoize]
parse :: fn(src: in String) -> Ast { ... }
// is exactly
parse :: memoize(trace(fn(src: in String) -> Ast { ... }))

#[flags, debug]
Perm :: enum { read, write, exec }
// is exactly
Perm :: flags(enum { read, write, exec })
#(debug(Perm))
```

- **The return type decides the role.** A function that returns the same kind it takes (a type for a type, a function for a function)
  **replaces** the value, and the name binds to the result. A function that returns `Code(.item)` **adds** its code right after the declaration.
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
where E.Info is .variants(v) && !v.hasPayload {
    return #{
        enum(#(flagTag(v)), open) {
            #for (x, i) in (#(v.variants), 0..) { #(x.ident) = #(1 << i) }
        }
    }
}

// std: a derive, from the record's members
debug :: fn($T: type) -> Code(.item) where T.Info is .record(_) {
    return #{
        extend #(T) {
            debug :: fn(self: in Self, w: inout Writer) {
                #for f in #(T.Info.members) { w.write(#(f.name)); self.#(f.ident).debug(w) }
            }
        }
    }
}

// std: a wrapper; the inliner removes the extra call
trace :: fn(f: $F) -> F where F.Info is .function(_) {
    return fn(...args: F.Params) -> F.Result {
        log(f"enter {F.Info.name}")
        defer log(f"leave {F.Info.name}")
        return f(...args)
    }
}
```

### Hygiene

Every identifier carries the scopes it was written in, and a quote adds its own (Racket's sets of scopes). A name resolves only to a declaration
whose scopes it can see, so equal text is not the same name.

- **Locals a quote declares are fresh.** They can't capture or shadow the user's names:
  ```text
  swap :: fn(a: Ident, b: Ident) -> Code(.stmt) { return #{ tmp := #(a); #(a) = #(b); #(b) = tmp } }
  tmp := 1; x := 2
  #(swap(tmpId, xId))                    // the quote's tmp is not the user's: the swap works
  ```
- **Members and item-level declarations keep their names**, since making them is the point (`#{ extend #(T) { contains :: ... } }`,
  `#{ appleCount :: 0 }`). This is Rust's split. Two expansions that declare one item-level name are the ordinary duplicate error.
- **Free names in a quote resolve where the quote is written**, so `log` in std's `trace` is std's `log` whatever the user has in scope.
- **Spliced code keeps its own scopes:** a user's body spliced into a quote still sees the user's names, not the quote's.
- **`break` and `continue`** in spliced code bind to the nearest construct in their own scopes, so a quote's loop is invisible to them, and
  `break` means what it meant where it was written. A quote's labels are fresh; a user's label can be spliced in.
- **Three ways out:**
  ```text
  `it                                     // the insertion site's `it`, to use or declare (Jai's backtick)
  Ident.make(f"get{f.name.capitalized()}") // a computed name at the insertion site
  Ident.fresh("cache")                     // a unique name nobody can write: cache$1, cache$2, ...

  each :: fn.syntax(each, xs: .expr, body: .block) -> stmt {
      #{ for `it in #(xs) { #(body) } }    // the user's block sees `it`
  }
  each nums { print(it) }
  ```
- **String code is not hygienic**, as in Jai: every name in `Code.parse(s, ...)` resolves at the insertion site, and its locals can capture.
  `Code.parse(s, .stmt, scope = .caller)` resolves in the caller's scope instead (Jai's `#insert,scope()`), for a function that inserts on someone
  else's behalf.
- **Nested quotes** are allowed. `#( )` belongs to the innermost quote and is evaluated when that quote is built; an outer value reaches an inner
  quote as an ordinary value captured by the generated code. There is no level syntax.
- **`fn.syntax` forms follow the same rules**: a form's builder returns a quote, and a desugaring's own names (the `it` of a `for`) are fresh.

### Generated files

Every insertion is written to a file, as in Jai, so it can be read, stepped through and compared:

```text
.build/generated/user/perm.dk.gen.dk

// generated: do not edit
// #[flags] at user/perm.dk:12:1  (std/flags.dk:4)
Perm :: enum(u8, open) { read = 1, write = 2, exec = 4 }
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

The record of section 25 is what these functions read. It needs: `open` on an enum (in `VariantsExtra`), a member's name as an `Ident` (`f.ident`,
for `self.#(f.ident)`), and `Params` and `Result` as types on a function type. Purity for `memoize` waits for effects.
