# Front-end language: syntax and extension design (draft)

Status: design only, nothing here is built. First written 2026-11-23 from the design discussion, revised the same day
(one annotation syntax, explicit compiler bindings, table-based matching), and extended with the single-pass grammar,
the task scheduler and the parser machine (sections 16 to 18), then generics, traits, calls, operators and trust
(sections 19 to 25). This file is not wired into `mod.rs`: it describes the
front-end language that lowers to DIL, not DIL itself. Names marked *(placeholder)* are not decided; section 28 lists
every open point.

## 1. Principles

- Surface syntax is data. A `fn.syntax` declaration evaluates to an ordinary value that can be read, built and
  transformed by comptime code.
- Everything that can be written in the language is written in the language, like Swift: the compiler provides
  primitives, the standard library defines the types (`u8`, `Array`, `Optional`, the syntax data model).
- Anything the compiler exposes is declared in the language and bound to the compiler by an explicit attribute, so
  there is no hidden table: the declaration is readable source and the compiler checks it.
- One annotation syntax: `@name(args)`. It carries flags, layout, versioning and compiler bindings alike.
- Imports are explicit. The only implicit name is `builtin`, and only inside the stdlib's `compiler` module tree.
- The IR is part of the language: `fn.ir` bodies and `#ir` snippets use the existing DIL text syntax, and language
  types and IR types convert into each other.
- Operators are declared as data (`@operator`, one declaration per token and fixity, fixed precedence groups) and
  overloaded with ordinary functions (`fn.op`); the lexer never consults the grammar (section 22).
- No native plugins, no `dlopen`, no generated Rust. Syntax rules are pure data.

## 2. Lexical

```text
// comment
'for'  '<'  '=>'     a single-quoted token: must lex as exactly one token
"text"               a string
%x  @x               SSA name / symbol inside IR
@name(args)          an attribute or a value directive (section 3)
.x                   implicit member of the expected type (an enum variant or a static function)
```

`.x` is an implicit member expression, as in Swift. Given an expected type it resolves to a variant or static function
of that type. When the expected type is a union it looks through the members and requires exactly one match.
Outside IR bodies `@name` starts an attribute or directive; inside an IR region `@name` is a symbol reference.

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

@packed
S :: struct { a: i3, b: i5 }
```

- An **attribute** is `@name(args)` written before what it annotates: a declaration, an enum variant, a struct field,
  a union member, or a type-constructor expression (`return @transparent struct { ... }`). Zero or more may precede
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
- Attributes so far: `private`, `inline`, `shadow`, `since(N)`, `deprecated("...")`, `packed`, `reorder`,
  `transparent`, `niche`, `compiler(path)`. The marker attribute (section 4) is a placeholder. `@private` also covers plain constants (`@private limit :: 10`); `@private(file)` limits a name
  to its file, and plain `@private` to its package (section 6).
- One paren group after `fn` is always the parameters.
- A dotted part after `fn` is a flavour (`fn.ir`, `fn.syntax`): it decides how the declaration is read and lowered.
  Attributes never change that.
- A function may be redeclared with a different signature, which makes an overload, resolved by argument types. Ties
  are errors. Only function flavours overload; any other redeclaration is an error.

## 4. Types and the mapping to the IR

Language types lower to IR types one to one, and IR types (`i64`, `index`, `!llvm.ptr`, `memref<...>`) are valid
language types. IR code can see layout, so the mapping is a contract.

```text
struct { a: A }            struct<reorder, a: A>    the front end emits the IR layout word `reorder` by default; `@repr(c)` emits `c`
union { ... }              union<...>
enum with payloads         union<variant structs, each starting with the tag>   tag = iN, the smallest width that fits (or `enum(u8)`)
enum with payloads, @repr(c)   struct<tag: iN, payload: union<...>>      the C shape, only when asked
enum with no payloads      iN
tuple, function type       tuple<...>, function type
@transparent struct        exactly its single field's IR type
Foo<T> generic             type.def @Foo<T: type> = ...
marked (host) types        no IR type: an error in any IR signature
```

- Layout is declared, never guessed: a type's layout follows a fixed, documented rule, and `fn.ir` code that touches a
  type uses `layout.offset_of`. C layout is followed only when asked (`@repr(c)`), as in other languages: C has no
  standard for enums with payloads, so the default enum layout is the compact one. Optimizations that depend on values
  (`@niche`) are opt-in on the type.
- **Enum layout.** The tag is the first byte of every variant, so a variant is `struct<tag, its fields...>` and the
  enum is the union of them; the size is that of the largest variant, and reading the tag is a one-byte cast. An enum
  may declare `common` fields, placed after the tag in every variant at the same offsets, so they are readable without
  matching (`info.size`). `@repr(c)` selects the C shape `struct<tag, payload: union<...>>` for interop.
  The front end writes each variant struct with the IR layout word `c` and puts the fields in this order: tag, the common
  fields (smallest to largest as declared, so they fill 24 bytes with no padding), then the variant's own fields
  largest-first. It must not use `reorder` on a variant struct: that sorts by alignment and moves the tag off offset 0
  (checked: the tag lands at 30), which breaks the common prefix.
  A `match` on a place binds by reference, because fields such as self-relative pointers are defined by their own
  address.
- Parameter modes map to the IR ownership attributes (`own`, `borrow`, `mut`, `out`), so the ownership verifier runs on
  language functions and `fn.ir` alike.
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
UInt :: fn($N: usize) -> type { return @transparent struct { raw: int(N) } }     // int(N): the one integer primitive (placeholder home)
SInt :: fn($N: usize) -> type { return @transparent struct { raw: int(N) } }
u8 :: UInt(8)   u32 :: UInt(32)   i32 :: SInt(32)   usize :: UInt(...)

Ptr   :: fn($T: type) -> type { return @transparent struct { raw: !llvm.ptr } }           // T is a phantom
Slice :: fn($T: type) -> type { return struct { ptr: Ptr(T), len: index } }               // a view
Array :: fn($T: type) -> type { return struct { ptr: Ptr(T), len: index, cap: index } }   // owning, growable
Bool  :: enum { false, true }
Optional :: fn($T: type) -> type { return enum { none, some(T) } }

opt_type   :: fn.syntax('?', t: .type) -> type { builtin.node.type_app(Optional, t) }
slice_type :: fn.syntax('[', ']', t: .type) -> type { builtin.node.type_app(Slice, t) }
```

- `uX` of any width is `UInt(X)`. Signedness lives in the language's operations, not in the IR type, so a `u8` is an
  `i8` in the IR.
- At compile time the allocator is the evaluated module's host arena, released as one unit when the module is done.
- The compiler knows no collection type. The generic library types the compiler must read (`Array`, `Optional`) carry
  compiler bindings in their definitions (section 10); the compiler knows their fields, never their behavior.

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
- Syntax activates a whole package's (or module's, see section 28) exported forms; there is no per-form selection (so a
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
  @private Bind  :: fn.syntax(ssa: .ssa, '=', v: .expr) { builtin.node.ir_bind(ssa, v) }
  @private Ret   :: fn.syntax('->', t: .type) { t }
  @private Binds :: fn.syntax('(', bs: .many(Bind, ','), ')') { bs }
  ir_snippet :: fn.syntax('#', 'ir', binds: .opt(Binds), r: .opt(Ret), body: .ir_region) -> expr {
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
  must equal the IR type that `T` maps to; because of `@transparent`, the context's language type decides the meaning.
- **Verification.** The snippet is inlined into the enclosing function and the normal checks (types, dominance,
  ownership) run on the whole function. Diagnostics point at the exact line inside the snippet.
- **Symbols.** `@name` inside the IR region resolves through the language's scope and explicit imports to the mangled
  symbol.
- It is allowed in runtime and comptime code, and not in a `fn.syntax` body under the v1 body restriction.

## 9. `fn.syntax`

```text
@attr...
Name :: fn.syntax( item, item, ... ) [-> Category] { call-only body }

item  := ident ':' Kind          capture (an ident without a kind is an error)
       | 'tok' [':' Kind]        exact token when the kind is omitted (default .token)
Kind  := .leaf | SyntaxName | 'tok' | .one_of(k, ...) | .opt(k) | .many(k, sep) | .some(k, sep)
Leaf  := token iden literal string expr stmt block binder pat type item call_block ssa ir_region
Category := stmt expr item type pat
```

- `-> Category` makes an entry form: it is the surface of a statement, expression, item, type or pattern, and it must
  start with a literal token. No `->` makes a sub-pattern, usable only as a kind. Operators are not supported yet.
- The kind position is an ordinary compile-time expression of type `Kind`. Naming an earlier `Syntax` constant means
  that sub-pattern. A form can't name itself or a later one in v1 (section 16): recursion goes through builtin kinds.
- A token item may be named: `how: .one_of('while', 'until')` captures which token matched.
- Captures reach the body as named parameters, in order, typed by their kind. Literal tokens carry no value and are
  not parameters.

| kind | capture type |
|---|---|
| `.iden` / `.token` / `'tok'` | `Ident` / `Token` / `Token` |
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
ShapeId :: @transparent struct { @compiler(Shape.raw) raw: u32 }          // a declared sub-pattern, by name

Atom :: @compiler(Kind.Atom.leaf) Leaf | @compiler(Kind.Atom.shape) ShapeId | @compiler(Kind.Atom.token) Token
Alt  :: struct { @compiler(Kind.Alt.of) of: Array(Atom) }                 // .one_of(...)
RepOf :: @compiler(Kind.RepOf.atom) Atom | @compiler(Kind.RepOf.alt) Alt
Rep  :: struct {                                                          // .opt / .many / .some
    @compiler(Kind.Rep.of)   of: RepOf,
    @compiler(Kind.Rep.mode) mode: Mode,
    @compiler(Kind.Rep.sep)  sep: ?Token,
}
Kind :: @compiler(Kind.atom) Atom | @compiler(Kind.alt) Alt | @compiler(Kind.rep) Rep

Name :: @compiler(Name.ident) Ident | @compiler(Name.token) Token
Item :: struct { @compiler(Item.name) name: Name, @compiler(Item.kind) kind: Kind = .token }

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
          { name = 'for' },
          { name = x,    kind = .binder },
          { name = 'in' },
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
  argument. The exact rule is a detail to settle (section 28).
- The compiler side is a registry built by a derive on Rust types and a macro for builtin functions. The same registry
  supplies `BuiltinId`s to the matcher's plans (section 13).

## 11. Flavour declarations (the prototype of `fn.syntax`)

```text
@private KindAnn   :: fn.syntax(':', k: .expr) { builtin.syntax.kind_of(k) }    // k is evaluated at comptime as a Kind
@private ItemPat   :: fn.syntax(name: .one_of(.iden, .token), ann: .opt(KindAnn)) { builtin.syntax.item(name, ann) }
@private ResultAnn :: fn.syntax('->', c: .iden) { variant_named(Category, c) }

fn.syntax :: @fn.flavour(
    attrs:  allow(private, inline, shadow, since(int), deprecated(string)),   // placeholder spelling
    items:  .many(ItemPat, ','),
    result: .opt(ResultAnn),
    body:   .call_block,
)

@private IrParam :: fn.syntax(name: .ssa, ':', t: .type) { builtin.syntax.ir_param(name, t) }

fn.ir :: @fn.flavour(
    attrs:  allow(private, inline, since(int), deprecated(string)),
    items:  .many(IrParam, ','),
    result: .opt(ResultAnn),
    body:   .ir_region,
)
```

- `NAME :: @fn.flavour(...)` states a flavour's four parts: the attributes it accepts, the item grammar of its parameter
  list, its result rule and its body kind. The name comes from the left side, so `fn.syntax` declares the member
  `syntax` of the `fn` family. A dotted left side is allowed only for flavours, in the compiler tree.
- A flavour is an ordinary constant of type `Flavour`, so tools and scripts can read how it is defined. A reflection
  call returns a form's `Signature` as a value; the docs generator and hover are functions over it.
- It is self-hosting. A small hand-written seed in the compiler reads the first `fn.syntax :: @fn.flavour(...)`; after
  the compiler module loads, the definition is read again through the language and compared with the seed.

## 12. Forms (examples)

```text
@private Step :: fn.syntax('step', n: .one_of(.iden, .literal)) { builtin.node.step(n) }

for_in :: fn.syntax('for', x: .binder, 'in', it: .expr, s: .opt(Step), body: .block) -> stmt {
    builtin.node.for(x, it, body, step: s)
}

unless :: fn.syntax('unless', c: .expr, body: .block) -> stmt {
    builtin.node.if(builtin.node.not(c), body)
}

@private Arm :: fn.syntax(p: .pat, '=>', e: .expr) { builtin.node.arm(p, e) }
match_ :: fn.syntax('match', s: .expr, '{', arms: .many(Arm, ','), '}') -> expr { builtin.node.match(s, arms) }

loop_kw :: fn.syntax('loop', how: .one_of('while', 'until'), c: .expr, body: .block) -> stmt { ... }  // how = the matched Token
```

A user file and the optional build program:

```text
use std.core
use std.io

foreach :: fn.syntax('foreach', it: .expr, 'as', x: .binder, body: .block) -> stmt { for_in(x, it, body) }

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
- `builtin` is implicit in that tree and is the namespace of the bodiless `@compiler` functions (parsers, node
  constructors, syntax helpers, `check`, registration). It appears only as `builtin.X(...)` or in a kind reference,
  never as a value. Elsewhere it is an ordinary unbound name.
- Target primitives are IR types and ops (`fn.ir`), not `builtin`.
- Compiler primitives, the complete list: the IR types and ops; `int(N)`; the marked host types; every `@compiler`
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
- **`.Type`.** Every value has a reserved member `Type`, its static type, evaluated without running anything:
  `fn(a: Numeric, b: a.Type) -> a.Type`. It is limited to a path of names and fields in scope, so signatures elaborate
  left to right; `f().Type` is an error. `Type` can't be declared as a field, method, variant or associated name. It
  chains with associated types (`a.Type.Wide`) and is a type name in the body.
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
    r.op(==, (T) -> Bool)                      // a required operator overload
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
  `trait(T) { ... }` is sugar that writes these calls.
- `method` takes a receiver and `function` is static (`fn` is a keyword). Slot order for `dyn` is registration order.
  `r.method(..., static: true)` keeps a member out of a vtable.
- **One body, two modes.** In *Check* mode (the subject is a concrete type) the registration calls look the member up in
  the type's member table and record any failure with its reason. In *Collect* mode (the subject is the opaque binder of
  a generic) they only record the requirement, and that list is what a generic body may use (checked at definition) and
  what a vtable is built from. Collection stops at the first step that needs a concrete subject (`for f in fields_of(T)`):
  what was registered before it is still known, the rest is checked at instantiation, and the result carries
  `complete = false`.
- Satisfaction is structural: a type satisfies a trait if it has the members with exactly the required signatures.
  There is no `impl` conformance. Trait functions must be pure (the effect check); that is what makes the results
  cacheable. Defaults and provided methods are not requirements: they live in `extend` (a blanket `extend Bark { ... }`).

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
dyn_type :: fn.syntax('dyn', t: .type) -> type { builtin.node.type_app(Dyn, t) }              // sugar: `dyn Shape`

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
- `<` and `>` are plain operators (generics use `$T`), so there is no `>>` splitting. `x?.y` lexes as postfix `?` then
  `.y`. There are no word operators (`and`, `or`, `not`): only symbol runs are operators.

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
  Operator :: struct { token: Token, fixity: Fixity, group: ?Group, lazy: Laziness = .none }
  ```
- Groups are a fixed stdlib enum in v1, tightest to loosest after postfix and prefix: `shift`, `multiplication`,
  `addition`, `range`, `comparison` (non-associative: `a < b < c` is an error), `logical_and`, `logical_or`,
  `assignment` (right-associative). Bitwise operators follow Swift, not C (`&` with multiplication, `|` and `^` with
  addition), so `a & b == c` means `(a & b) == c`. Prefix and postfix bind tighter than every infix group and need no
  group. User-defined groups are later (they need partial-order merging across imports). The parser's binding powers
  are dense integers derived from the group order, in the same layered tables as forms.
- `lazy: .rhs` is a property of the operator, so every overload agrees. The overload's parameter is an ordinary
  `Bool`; the right side is evaluated on first use inside the body (call-by-need), which is a branch once inlined.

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
  `clock`, `random`, and `unsafe` (= `asm` | `ffi`, which implies all). Granted per package by the root script:
  `w.grant("codegen", .fs_read("src/**"), .fs_write(build_dir))`, `w.grant("legacy_native", .all)`. The default is none.
- **Static effects.** Each function has an effect set inferred from the ops and builtins it calls (builtins and
  dialect ops declare theirs; `asm` and extern calls are `unsafe`). Effects flow to callers. A comptime run is checked
  once at its start against the grant of the package that defines the running code. A package calling another's
  effectful function needs that effect itself, which closes the confused-deputy case without stack inspection. Own
  code passed to external code as a callback keeps its own power, since external code can't name it.
- **Dynamic backstop.** Every host function that touches the outside world checks the running task's grant, for calls
  the static analysis can't see. The VM refuses to load a function whose effect set exceeds the task's grant: one
  check at load, nothing per instruction.
- **Asm and ffi** run only under the `.all` grant (the VM and the JIT refuse otherwise), because they can issue a
  syscall around the checks. `unsafe` infects callers, except through a contained-boundary attribute (spelling open)
  that states a narrower effect set for callers; only an `.all` package may write it.
- Files read by comptime code join the unit's cache key with their content hash. `clock`, `random` and `env` make a
  result uncacheable unless granted explicitly. Effect sets are part of a package's interface hash. Per-package limits
  (`w.limit("pkg", fuel: ..., mem: ...)`) use the VM's fuel and allocation tracking.
- Diagnostics name the chain ("`gen.tables` needs `fs.read` through `std.fs.read_all`; package `gen` has no grant;
  grant it in `build.dk`").

## 24. Numbers (the integer layer)

Status: SInt/UInt/Mask with lanes are decided; the rest of this section is *proposed* until marked otherwise in
section 28. Scalars are the lane count 1, so one set of operators covers every width and lane count (the IR's `arith`
ops accept scalars or vectors of them).

```text
lanes_of :: fn($E: type, $K: usize) -> type {      // a lane count of 1 is the scalar IR type, never vector<1xT>
    if K == 1 { return E }
    return vector(E, K)                            // `int(N)` and `vector(E, K)`: compiler-tree type functions
}

SInt :: fn($N: usize, $Lanes: usize = 1) -> type { return @type_info(.integer(signed: true, bits: N, lanes: Lanes)) @transparent struct { raw: lanes_of(int(N), Lanes) } }
UInt :: fn($N: usize, $Lanes: usize = 1) -> type { ... signed: false ... }
Mask :: fn($Lanes: usize = 1) -> type { return @transparent struct { raw: lanes_of(int(1), Lanes) } }
Bool :: Mask()
i32 :: SInt(32)     u8 :: UInt(8)     i32x4 :: SInt(32, 4)     f32 :: Float(.f32)     f32x8 :: Float(.f32, 8)
```

- A comptime value parameter may have a default; an omitted argument takes it, and `SInt(32)` and `SInt(32, 1)` are one
  instantiation. `Float` takes a format and not a bit count (`bf16` and `f16` are both 16 bits); `Mask` has no width.
- Generic code reaches the pieces through `extend` (`SInt($N, $K) { Scalar :: SInt(N); Unsigned :: UInt(N, K); bits :: N;
  lanes :: K; splat; zero; min; max }`), not through a separate `Simd` type. Kinds are traits (`Signed`, `Unsigned`,
  `Integer`) answered from the type info of section 25.
- One body per kind covers every width and lane count; IR appears only at the leaves. Multiplication and conversions are
  written in the language (`a.to(Wide) *% b.to(Wide)`, then check that it fits).
- **Overflow (proposed).** `+ - *` and prefix `-` are checked and trap with a message (`cf.assert`), in every build, and
  the optimizer removes the checks it can prove. `+%` wraps and `+|` saturates (Zig's spelling); `overflowing_add` and
  friends return `(value, Bool)`. A vector `+` traps if any lane overflows.
- **Comparisons.** `.==`, `.<` and the rest are lane-wise and return `Mask(lanes)` (a plain `Bool` for scalars); `==`
  returns one `Bool` (all lanes equal); `<` exists for scalars only. `.&` and `.|` combine masks. `any`, `all` and `select`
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
- **IR first.** The language's own struct and enum forms don't exist yet, so the record is defined in IR (a `type.def`
  with a tagged union payload) and `type_info` is a compiler-provided function. The language-to-IR mapping is one to one
  (section 4), so when the language can declare `TypeInfo` it must produce the identical IR type; a test compares the two.
  First slice: integers, floats, masks, pointers, arrays, plain structs (members with names, types and offsets), and
  `ctor` and `args`. Enums with value names, functions, attributes and argument names come after.
- **The record in the language.** One enum with `common` fields, so `info.size` needs no match and a `match` is checked:
  ```text
  TypeInfo :: enum(u8) {
      common { flags: Flags, align: u16, index: u32, size: u64, name: RelStr, origin: RelPtr(Origin) }
      Int      { signed: Bool, bits: u32, lanes: u32 },
      Float    { format: FloatFormat, lanes: u32 },
      Mask     { lanes: u32 },
      Pointer  { to: RelPtr(TypeInfo) },
      Array    { len: u64, elem: RelPtr(TypeInfo), form: ArrayForm },     // array, slice or vector
      Record   { members: RelSlice(Member), layout: Layout, is_union: Bool },
      Variants { variants: RelSlice(Variant), tag_type: RelPtr(TypeInfo) },
      Function { params: RelSlice(Param), result: RelPtr(TypeInfo) },
      Opaque,
  }
  ```
  With the compact default layout the tag is at offset 0, the common fields fill the first 24 bytes with no padding, and
  a record is 40 bytes (the largest variant's own fields are 16). Checked in the IR (88 layout queries, the VM and the
  JIT agree, and the raw bytes of a stored record read back right in both): the union of the variant structs is 40 bytes
  aligned to 8; tag, flags, align, index, size, name and origin sit at 0, 1, 2, 4, 8, 16 and 20 in every variant; the
  variant fields start at 24 (`Array`: len 24, elem 32, form 36). Self-relative pointers (`RelPtr`, `RelSlice`,
  `RelStr`) are offsets from the address of the field that holds them, so they are read through the original record,
  never a copy. The Rust writer derives every offset from this declaration (bound with `@compiler`) and stores through
  the VM's aggregate store. The vtable header (`VTableHeader`) follows the same style; there are no trait records.
- **The IR's `type` dialect** (`type.def`, `type.trait`, `type.if`/`type.yield`) stays the mechanism for kind dispatch
  *inside* IR bodies (integer against float, an exact type), resolved at specialization. It can't see signedness or
  constructor identity. The split: language-level questions (overload selection) from type info at comptime; kind
  dispatch inside a body from `type.if`. A small extension is proposed: shape queries (`"vector"`, `"scalar"`) so `any`,
  `all` and `select` can be one generic IR body.
- **Traits at run time: only vtables.** A trait is a comptime function; its requirement list, `complete` flag and
  satisfaction answers live in the compiler's cache, and its types are comptime-only (marked), so a trait has no runtime
  record. Static dispatch is resolved by monomorphization. Dynamic dispatch needs the vtable only: a constant global with
  a small header (size, align, drop, a pointer to the type's record) and the slots in the trait's registration order,
  built where the coercion `p.as_dyn(Shape)` happens for that concrete type, on demand and deduplicated by
  (type, trait). Comptime code can still read a trait's requirements through the comptime `Requires` value.
  Optional and later: downcasting an `Any` to a trait object (`any.as_dyn(Tr)`, `any.satisfies(Tr)`) needs a table keyed
  by trait identity (a hash) with sorted (type index, vtable) pairs, emitted only for traits the program downcasts to and
  holding no names or requirement lists. The trait argument must be a comptime constant, and only canonical witnesses
  take part. An attribute (spelling open) leaves a type out of run-time info. `Dyn` is the static path and `Any` the
  dynamic one.
- **Storage** of the records (blob layout, tables, string pool, dedup across units, `.dilm`) is the next topic.

## 26. Definition-time errors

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
  field type; `.Type` on a call or a non-path; `Type` declared as a member name; a mixed trait and type `|` or `&`.
- Traits and extensions: a trait function that is not pure; a bound failing at definition or instantiation (names the
  missing member and a similar one); two visible extensions defining the same member (names both); a stored field in
  `extend`.
- Calls: a field and a function of the same name (warning); `a.f` without a call.
- Traits and `dyn`: `Dyn(Tr)` of a trait whose collection stopped early (names the step) or with a member that isn't
  object safe (names it); a registration call outside `fn.trait`; a trait that is not pure.
- Numbers: a literal that doesn't fit its type; an integer vector of a lane count with no layout (not a power of two in
  memory); a mixed-signedness operator; an implicit conversion.
- Asm: device assembly (`ptx`, `amdgcn`) in a host function (E191, "this is device assembly and the code is for the host").
- Operators: a second `@operator` for the same (token, fixity); a declaration of a compiler-owned token; an infix
  declaration without a group; an overload without a visible matching declaration; an undeclared fixity for the
  whitespace around a token (strict, no fallback); a chained non-associative comparison; an unknown operator (suggests
  `use.syntax`).
- Trust: a syntax import of a package not on the trusted list written implicitly; an effect not covered by the
  package's grant (names the chain); `asm` or `ffi` without the `.all` grant; a dependency editing the trusted list.
- Each needs an E-code in `errors.rs`, a short structured message and a help, in the project's diagnostics style.
  Unmapped compiler members are a warning.

## 27. Rejected or removed along the way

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

Layout: `struct<tag, union>` as the default enum layout (compact is the default, `@repr(c)` asks for C); bit-packing a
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

## 28. Open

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
6. The name `@transparent`, and whether `fn.ir` stays open or is gated.
7. Whether a dotted declaration name stays flavour-only.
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
19. Type information (section 25): the record layout and tags, the first slice, the `type.if` shape queries, how the
    blob is stored (the next topic), whether `Any` downcasts to a trait object are ever needed (they are the only reason
    for a per-trait table; there are no trait records), and the attribute that leaves a type out of runtime info.
