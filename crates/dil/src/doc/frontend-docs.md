# Front-end documentation: comments, links, facts, and doctests (draft)

Status: design and implementation plan. Written 2026-12-02. Builds on `frontend-syntax.md` (surface syntax, forms,
attributes, inferred facts), `frontend-arch.md` (incremental units, stages, side tables), and DIL's 3-layer VM
isolation (`crates/dil/src/vm/isolate.rs`, `@noexit`, `fn.pure`, ISA-verified `asm.block` `OpFlags`).

Goals:
1. **Zero cost on normal builds**: lexing and parsing documentation comments must not allocate CST nodes or slow down
   compilation when docs are not requested.
2. **Fix Rust's doc shortcomings**: fewer syntaxes, no silent detached-doc bugs, first-class parameter docs, overload-
   and scope-aware intra-doc links, compiler-derived facts that cannot drift, and millisecond isolated doctests.
3. **One pipeline for every consumer**: LSP hover/signature help/rename, `dark doc`, `dark test --doc`, and compile-time
   reflection (`core/meta`) all read the same lazy doc model in `crates/frontend`.

---

## 1. Shortcomings in Rust's design and how Dark fixes them

| Area | Rust's shortcoming | Dark's design |
|---|---|---|
| **Syntax & AST bloat** | 5 forms (`///`, `//!`, `/** */`, `/*! */`, `#[doc = "..."]`); every `///` line desugars into a separate AST attribute node, bloating memory and forcing macros to see 20 attributes instead of one doc block. | **2 comment forms only**: `///` (outer item doc) and `//!` (inner file/module doc). `/* ... */` is strictly for commenting out code; `////...` is a plain divider comment. Comments stay side-channel in `TokenizedBuffer.comments` (zero CST bloat) and normalize lazily into one dedented Markdown string. `@doc(...)` is the sole attribute escape hatch (computed docs / `@doc(include = "...")`). |
| **Detached comments** | `/// Section header\n\nfn foo()` silently attaches `"Section header"` as `foo`'s doc comment. | **Strict adjacency**: `///` attaches only when immediately preceding the target (or its `@attributes` / `#[...]`) with **no blank line** between them. A detached `///` emits a warning with a fix-it (remove blank line or switch to `//`). |
| **Parameter & return docs** | No parameter- or return-level doc comments; docs drift when parameters are renamed, and LSP signature help cannot show per-parameter or return docs. | **First-class `///` on parameters, return types (`/// -> T`), and named tuple return fields**, plus struct fields, enum variants, generic binders, trait members, `extend` blocks, and `fn.syntax` items (and `> [!RETURNS]` for single-line signatures). Zero name duplication, rename-safe, and surfaced directly in LSP signature help and hover. |
| **Intra-doc links** | Clumsy namespace disambiguators (`struct@Foo`, `fn@Foo`), no links to parameters or generic binders, and no way to target a specific overload. | **Scope- and overload-aware `` [`...`] `` links**: resolves in the documented item's full scope (including its own parameters and `$T` binders), supports overload signatures (`` [`add(i32, i32)`] ``), trait conformances (`` [`Point: Eq`] ``), and `fn.syntax` forms (`` [`#ir`] ``, `` [`for`] ``). Validated by the compiler with did-you-mean diagnostics and updated by LSP rename. |
| **Drifting prose facts** | `# Safety`, `# Panics`, `# Allocates`, calling conventions, and layout notes are hand-maintained prose that goes stale. | **Auto-surfaced compiler facts**: `@unsafe`, `fn.pure`, `@noexit`, `cc = .c` / `.naked`, inferred facts (`allocates`, `io`, `usesContext`), `where` bounds, trait conformances, type size/alignment, and generated `fn.syntax` usage lines are derived from the compiler. Standard GFM callouts (`> [!SAFETY]`, `> [!PANICS]`, `> [!ERRORS]`, `> [!NOTE]`, `> [!WARNING]`) render natively in editors and can be lint-checked against compiler facts. |
| **Doctests** | `cargo test --doc` spawns `rustc` + linker per snippet (slow), depends on `# ` hidden-line hacks, and `compile_fail` passes on the wrong error. | **In-process incremental VM + automatic Layer 3 subprocess isolation**: auto-imports the documented module, wraps bare statements automatically, runs safe snippets in milliseconds on the VM, escalates untrusted FFI / memory-touching or trapping `asm.block` / `cc = .naked` to `--internal-vm-worker` via `OpFlags` + `@noexit`, and uses typed fence modifiers (`check`, `error(E270)`, `panic`, `exit(1)`, `abort`, `ignore`). |
| **Tooling fragmentation** | `rustc`, `rustdoc`, and `rust-analyzer` re-implement extraction, link resolution, and rendering separately. | **One shared `frontend::doc` model** consumed by LSP, `dark doc`, `dark test --doc`, and `core/meta`. |

---

## 2. Comment syntax and attachment rules

### 2.1 Lexical forms

- **`///` (outer doc comment)**: documents the syntactic item immediately following it.
  - A line starting with `///` followed by whitespace, newline, or non-`/` text is an `OuterDoc` line.
  - A line starting with `////` (4 or more slashes) is a **plain comment** (`Plain`), so divider banners like
    `////////////////////////////////////` never accidentally become documentation.
  - Consecutive `///` lines at the same indentation (including bare `///` blank lines inside a multi-paragraph doc
    block!) merge into a single `OuterDoc` comment entry.
- **`//!` (inner doc comment)**: documents the enclosing file/module (at the top of a file, before any declarations,
  or after plain header comments such as license headers).
  - Consecutive `//!` lines at the same indentation (including bare `//!`) merge into a single `InnerDoc` comment entry.
  - `//!` inside a file after declarations have already started is diagnosed as a misplaced inner doc comment.
- **`//` and `/* ... */`**: always `Plain` comments. There is no `/** ... */` or `/*! ... */` doc block syntax.
- **Spacing rule**: `///` and `//!` are exempt from `NoSpaceAfterCommentSlashes` (the third character is `/` or `!`,
  not missing whitespace). A single optional leading space after `///` or `//!` is stripped during normalization; common
  leading indentation across the block is dedented (preserving relative indentation for nested lists and code blocks).

### 2.2 Attachment rules

An `OuterDoc` comment block attaches to the next attachable target if and only if **no blank line** separates the
comment block from the target (or from the target's leading `@attribute` / `#[...]` stack):

```dark
/// Computes the Euclidean distance between two points.
///
/// Always returns a non-negative value.
@export("point_distance", cc = .c)
distance :: fn.pure(
    /// Starting point.
    a: Point,
    /// Ending point.
    b: Point,
) -> f64 { ... }
```

Allowed attachment targets:
- Top-level and local declarations: functions (`fn`, `fn.pure`, `fn.ir`, `fn.syntax`, `fn.suffix`, `fn.prefix`),
  `struct`, `enum`, `union`, `trait`, `extend`, constants (`::`), variables (`:=`), `@operator`, `@library`.
- Structural members:
  - **Function parameters** (value params, `$T` generic params, `$$x` bake params, `...rest` variadic params)
  - **Function return types** (`///` immediately before `-> R`) and **named tuple return fields** (`-> (/// ... \n name: T, ...)`)
  - **Struct / union fields** (including `using` fields)
  - **Enum variants** (unit and payload variants)
  - **Trait items** and **`extend` members**
  - **`fn.syntax` form items** (each item's `///` pairs with the form's generated usage line, per `frontend-syntax.md` §6)

Rules for edge cases:
- **Blank line breaks attachment**:
  ```dark
  /// Math helpers

  add :: fn(a: i32, b: i32) -> i32 = a + b
  ```
  `add` has **no** doc comment, and the `/// Math helpers` block emits warning `W_DETACHED_DOC` ("detached doc comment;
  use `//` for a section comment or remove the blank line to document `add`").
- **Plain `//` comments between `///` and the item**: a plain `//` comment interrupts doc attachment (and triggers the
  detached-doc warning on the orphaned `///`), preventing accidental attachment across `// TODO:` notes.
- **Attributes interspersed with `///`**: `///` may appear before or between stacked `@attr` lines on the same item
  with no blank line; all attached `///` groups concatenate in source order separated by a blank line.
- **`@doc(...)` attribute**:
  - `@doc("computed text")` or `@doc(expr)` where `expr: str` is evaluated at compile time (`#run`-style constant
    folding) and merged with any `///` comment on the item.
  - `@doc(include = "path/to/file.md")` includes external Markdown relative to the source file (path-checked and tracked
    as a file dependency for incremental rebuilds / LSP).
  - `@doc(hidden)` omits an otherwise public item from generated documentation (while still keeping it visible to
    internal LSP hover with a "hidden from docs" note).

### 2.3 Documenting return values

Return documentation adapts to the complexity of the function with zero grammar changes (Dark's parser already permits
newlines/comments before `->` and inside tuple types):

1. **Simple functions**: state the return value in the top `///` summary — no forced boilerplate:
   ```dark
   /// Returns the Euclidean distance between [`a`] and [`b`].
   distance :: fn(a: Point, b: Point) -> f64 { ... }
   ```
2. **Multi-line signatures (inline `///` on `-> R` and named tuple fields)**:
   ```dark
   /// Searches [`haystack`] for the first occurrence of [`needle`].
   find :: fn(
       /// Slice to search.
       haystack: Slice(u8),
       /// Byte sequence to look for.
       needle: Slice(u8),
   )
   /// Byte index of the first match, or `.none` if not found.
   -> Option(usize) { ... }
   ```
   For named tuple returns, each field takes its own `///` just like a struct field — giving per-field hover and
   completion docs when callers access `res.quotient` / `res.remainder`:
   ```dark
   /// Divides [`a`] by [`b`].
   divmod :: fn(a: i64, b: i64) -> (
       /// Truncated quotient (`a / b`).
       quotient: i64,
       /// Remainder with the sign of [`a`].
       remainder: i64,
   ) { ... }
   ```
3. **Single-line signatures with rich semantics (`> [!RETURNS]` callout)**:
   ```dark
   /// Parses a 64-bit signed integer in [`radix`].
   ///
   /// > [!RETURNS]
   /// > The parsed value on success.
   ///
   /// > [!ERRORS]
   /// > - [`ParseError.empty`] if [`s`] is empty.
   /// > - [`ParseError.overflow`] if the value exceeds `i64`.
   parse_i64 :: fn(s: str, radix: u32 = 10) -> Result(i64, ParseError) { ... }
   ```

Both inline `/// -> R` and `> [!RETURNS]` normalize into the same `FnDoc.return_doc` slot (plus
`FnDoc.return_field_docs` for named tuple returns). Writing **both** inline `/// -> R` and `> [!RETURNS]` on the same
function emits `DuplicateReturnDoc` so return docs cannot contradict each other.

---

## 3. Markup format, callouts, and intra-doc links

### 3.1 CommonMark + GFM callouts

Doc text is standard **CommonMark** with GitHub Flavored Markdown tables, strikethrough, task lists, fenced code blocks,
and **structured callouts**:

```dark
/// Reads `n` bytes from `ptr` into `dst`.
///
/// > [!SAFETY]
/// > - [`ptr`] must be valid for reads of [`n`] bytes.
/// > - [`dst`] must not overlap [`ptr`].
///
/// > [!PANICS]
/// > Panics if [`dst`].len < [`n`].
@unsafe
read_bytes :: fn(ptr: Ptr(u8), dst: Slice(u8), n: usize) { ... }
```

Recognized callout kinds:
- `[!NOTE]`, `[!TIP]`, `[!IMPORTANT]`, `[!WARNING]`, `[!CAUTION]` — standard GFM callouts.
- `[!RETURNS]`, `[!SAFETY]`, `[!PANICS]`, `[!ERRORS]`, `[!COMPLEXITY]` — semantic API callouts.

Benefits:
- Renders cleanly as-is in every LSP client (`MarkupKind::Markdown`), GitHub, and terminal viewers with zero custom
  parser extensions required for readers.
- Gives the compiler and doc linter structured hooks without inventing Doxygen `@tag` noise:
  - Optional lint: public `@unsafe` functions missing a `[!SAFETY]` callout.
  - Optional lint: functions returning `Result(T, E)` missing an `[!ERRORS]` callout.
  - Summary extraction: the first paragraph (up to the first blank line, heading, callout, or code fence) is the item's
    one-line summary for module indices and completion lists.

### 3.2 Intra-doc links

Any inline Markdown reference link whose label is code-formatted — `` [`target`] `` or `` [custom text][`target`] `` —
is resolved by the compiler against the documented item's full lexical scope:

| Syntax | Resolves to |
|---|---|
| `` [`x`] `` | Parameter `x` or generic binder `$x` of the documented function/type first; then item `x` in the enclosing scope (`use` imports included). |
| `` [`Point.distance`] `` | Field, method (including `extend Point`), associated constant, or enum variant `distance` of `Point`, or member `distance` of module alias `Point`. |
| `` [`add(i32, i32)`] `` | Specific overload of `add` whose parameter types match `(i32, i32)`. |
| `` [`Point: Eq`] `` | Trait conformance `extend Point: Eq`. |
| `` [`core.option.Option`] `` | Qualified module/package path. |
| `` [`#ir`] ``, `` [`for`] `` | Active `fn.syntax` form in scope. |
| `` [`+`] ``, `` [`prefix -`] `` | Operator declaration (`@operator`). |

Diagnostics & IDE integration:
- **Unresolved link**: warning (or error under `--deny-broken-links`) pointing at the exact span inside the `///` line,
  with did-you-mean suggestions from the same scope table used by name resolution.
- **Ambiguous overload link**: if `` [`add`] `` matches multiple overloads in scope, links to the overload group page
  in `dark doc` (showing all overloads), or warns if a specific signature was expected and suggests the candidate
  signatures (`add(i32, i32)`, `add(f64, f64)`).
- **LSP support**:
  - `textDocument/definition` on `` [`Point.distance`] `` or `` [`dst`] `` jumps directly to the declaration/parameter.
  - `textDocument/rename` on parameter `dst` or function `distance` automatically renames every `` [`dst`] `` /
    `` [`Point.distance`] `` reference in doc comments!

---

## 4. Auto-surfaced compiler facts

Rendered documentation (both LSP hover and `dark doc`) combines the author's `///` prose with structured metadata the
compiler already computes, so API contracts cannot drift:

- **Signature & qualifiers**: visibility (`public` / `@private` / `@private(file)`), `fn.pure`, `@noexit`, `@unsafe`,
  `@export("sym", cc = .c)` / `cc = .naked`, `@extern(lib, ...)`, `where` constraints.
- **Inferred facts** (`frontend-syntax.md` §43): `allocates`, `io`, `usesContext`, `panics` / `noexit`, pure `asm.block`
  vs effectful `asm.block` (from `OpFlags`).
- **Type layout** (for concrete structs/enums/unions): byte size, alignment, `@repr` (`c` / `packed` / `transparent`),
  field offsets.
- **Traits & extensions**: implemented traits (`extend T: Tr`), blanket conformances, and extension methods grouped by
  originating module.
- **Syntax forms (`fn.syntax`)**: generated usage line plus each form item's inline `///` description.

---

## 5. Doctests: fast, isolated, and exact

### 5.1 Fence modifiers

Fenced code blocks starting with ```` ```dark ```` (or bare ```` ``` ```` inside `.dk` doc comments) are doctests.
Modifiers are space-separated words after `dark`:

| Fence | Behavior |
|---|---|
| ```` ```dark ```` | Compile and execute; must complete normally (`CallOutcome::Return` / `IsolatedOutcome::Return`). |
| ```` ```dark check ```` | Parse, name-resolve, and typecheck only; do not execute. |
| ```` ```dark error(E270) ```` | Must fail compilation and emit diagnostic code `E270`. Passes **only** if `E270` is reported. |
| ```` ```dark error ```` | Must fail compilation with any error (discouraged in favor of `error(EXXX)`). |
| ```` ```dark panic ```` / ```` ```dark panic("out of bounds") ```` | Must panic at runtime (optionally asserting message substring). |
| ```` ```dark exit(1) ```` | Must terminate via `exit(1)` / `_exit(1)` (verified via `CallOutcome::Exit(1)` / `IsolatedOutcome::Exit(1)`). |
| ```` ```dark abort ```` | Must abort (verified via `CallOutcome::Abort` / `IsolatedOutcome::Abort`). |
| ```` ```dark ignore ```` | Display only; never compiled or executed. |
| ```` ```dark no_run ```` | Alias for `check` (or full lowering without execution, useful for examples doing real I/O). |

Other language fences (```` ```dil ````, ```` ```json ````, ```` ```text ````, etc.) are rendered only and not executed
as Dark doctests (future: ```` ```dil check ```` can verify DIL snippets directly through DIL's verifier!).

### 5.2 Boilerplate elimination and hidden setup

To avoid Rust's `# ` hidden-line clutter:
1. **Auto-import**: every doctest automatically gets `use <documented_package>.<documented_module>.*` (public items of
   the module being documented) in scope.
2. **Implicit `main` wrapping**: if the snippet defines no `main :: fn`, top-level statements and expressions are
   wrapped in `main :: fn() { ... }`, while top-level declarations (`struct`, `enum`, `fn`, `use`) are hoisted to file
   scope automatically.
3. **Optional hidden setup** (for the remaining ~5% of cases needing fixtures):
   - A fenced ```` ```dark setup ```` block is invisible in rendered HTML/hover, prepended to subsequent doctests in the
     same doc comment (no per-line `# ` prefix needed!).
   - Leading `//!` / `///` line-level `# ` hiding is **not** needed when `setup` blocks exist (open question in §8
     whether to support single-line hiding as well).
4. **Source-span remapping**: every diagnostic or panic inside a synthesized doctest maps its byte offsets back to the
   exact file, line, and column inside the original `///` comment.

### 5.3 Execution & 3-layer termination isolation

Doctests execute directly on Dark's compiler + VM infrastructure without spawning a linker or external toolchain per
snippet:

1. **Incremental sharing**: `dark test --doc` compiles the target package once in a `Frontend` session, then compiles
   each doctest as a lightweight virtual file against the already-checked package units.
2. **Automatic isolation tier selection** (reusing `crates/dil/src/vm/isolate.rs`):
   - **Fast path (in-process VM / JIT, Layers 1 & 2)**:
     - Used when `!isolate::needs_subprocess_module(&ctx, &module)` — i.e., no unmarked external FFI (`@noexit` and
       `fn.pure` externs stay in-process, as do VM-intercepted `malloc`/`exit`/`abort`), no `cc = .naked`, no
       `llvm.unreachable`, and any `asm.block` has `OpFlags::PURE` without `ASM_SUBPROCESS_FLAGS` (register-pure).
     - Calls `Vm::call_isolated(&main_sym, &[])`: intercepts `exit`, `_exit`, `_Exit`, `quick_exit`, `abort`,
       `ExitProcess`, and panics cleanly in-process via `RuntimeFn` + `NativeGuard` (`setjmp`/`longjmp`).
     - Runs in microseconds per doctest.
   - **Isolated path (Layer 3 subprocess worker)**:
     - Triggered automatically when `isolate::needs_subprocess_module(&ctx, &module)` is `true` (unmarked external C
       calls, memory-reading/writing or trapping/terminating `asm.block`s, `cc = .naked`, `llvm.unreachable`) or when a
       per-doctest timeout is enforced on potentially diverging code.
     - Runs via `isolate::run_isolated(&self_exe, ...)` (`--internal-vm-worker`), capturing `Return`, `Exit(code)`,
       `Abort`, `Signal(sig)`, `Timeout`, `Error`, plus `stdout` / `stderr`, without ever threatening the compiler or
       test runner process.

---

## 6. Architecture & implementation plan

### 6.1 Layer 1: Lexer comment classification (`crates/common/src/lexer/`)

**Files**: `token_buffer.rs`, `engine.rs`, `chunks.rs`.

Currently `TokenizedBuffer.comments` stores `Vec<Span>` and merges adjacent `//` lines indiscriminately, while
`L::COMMENT_NEEDS_SPACE` reports `NoSpaceAfterCommentSlashes` on `///` and `//!`.

Changes:
1. Introduce `CommentKind` and `CommentEntry` in `token_buffer.rs`:
   ```rust
   #[derive(Clone, Copy, PartialEq, Eq, Debug)]
   pub enum CommentKind {
       Plain,    // `// ...`, `////...`, `/* ... */`
       OuterDoc, // `/// ...` (not `////`)
       InnerDoc, // `//! ...`
   }

   #[derive(Clone, Copy, PartialEq, Eq, Debug)]
   pub struct CommentEntry {
       pub span: Span,
       pub kind: CommentKind,
       pub indent: u32,
   }
   ```
   Keep `TokenizedBuffer.comments: Vec<CommentEntry>` (only 4 bytes larger per comment *block*, zero tokens added, zero
   CST nodes added).
2. In `engine.rs::lex_line_comment`:
   - Classify the prefix before checking `COMMENT_NEEDS_SPACE`:
     - `///` followed by non-`/` (including `\n` / EOF) → `CommentKind::OuterDoc`, prefix length `3`.
     - `//!` → `CommentKind::InnerDoc`, prefix length `3`.
     - Otherwise → `CommentKind::Plain`, prefix length `2`.
   - Exempt `OuterDoc` and `InnerDoc` from `NoSpaceAfterCommentSlashes` (only enforce on `Plain` `//foo`).
   - Continuation loop: for `own_line`, continue merging subsequent lines that have the **same `indent` AND same
     `CommentKind`** — allowing bare `///` or `//!` lines (with no trailing space) to stay inside the same doc block!
     (Previously `prefix_size = indent + 3` failed to merge a bare `///\n` line after `/// text\n` because the trailing
     space was absent.)
3. In `token_buffer.rs::add_comment` and `chunks.rs` (parallel chunk stitching):
   - Only merge across chunk boundaries when `last.kind == first.kind && last.indent == first.indent` and there is no
     blank line between them.
4. Keep existing helpers (`get_comment_text`, `is_after_comment`) working with `CommentEntry::span` and add
   `get_comment(&self, index: CommentIndex) -> CommentEntry` and `comments_before(&self, byte_offset: u32)`.

### 6.2 Layer 2: Lazy doc extraction & data model (`crates/frontend/src/doc/`)

New module `crates/frontend/src/doc/` with zero overhead unless queried:

- **`doc/mod.rs`**: public API on `Session` / `Frontend`:
  - `session.file_doc(file: FileId) -> Option<Arc<DocBlock>>`
  - `session.entity_doc(entity: EntityId) -> Option<Arc<DocBlock>>`
  - `session.fn_doc(entity: EntityId) -> Option<Arc<FnDoc>>` (item doc, per-parameter docs, `return_doc`, and
    `return_field_docs` for named tuple returns)
  - `session.member_doc(file: FileId, node: NodeId) -> Option<Arc<DocBlock>>` (struct fields, enum variants,
    named tuple return fields, `fn.syntax` items)
  - Cached lazily in `OnceLock` / `ConcurrentMap` side tables on `Session` (never populated during normal `dark build` or
    `dark run`!).
- **`doc/extract.rs`**:
  - Given a file's `Tokens` and a target `NodeId` (whose first token offset is `target_start`, including leading
    `@attributes`):
    1. Binary-search `tokens.comments` for the last comment ending before `target_start`.
    2. Walk backwards while the comment is `CommentKind::OuterDoc` and separated from the next line by **0 blank lines**
       (using `tokens.line_infos` to check `target_line == comment_end_line + 1`, skipping over stacked `@attr` / `#[...]`
       lines belonging to the same item).
    3. Strip `///` (or `//!`) and one optional space, dedent common indentation, and record a `LineMap` (`Vec<(usize, Span)>`)
       mapping each normalized Markdown byte range back to its exact byte span in the source file!
  - `find_detached_docs(file, tokens, tree)`: single linear scan over `OuterDoc` / `InnerDoc` entries not claimed by any
    attachable CST node → emits `W_DETACHED_DOC` / `W_MISPLACED_INNER_DOC` with fix-its.
  - Merge with `@doc("...")` / `@doc(include = "...")` / `@doc(hidden)` from `types/header.rs` (extending `CommonIds`
    with `doc`).
- **`doc/model.rs`**:
  ```rust
  pub struct DocBlock {
      pub raw_markdown: String,
      pub line_map: LineMap,              // markdown byte offset -> original file Span
      pub summary: Option<String>,        // first paragraph
      pub callouts: Vec<DocCallout>,      // [!RETURNS], [!SAFETY], [!PANICS], [!ERRORS], [!NOTE], ...
      pub links: Vec<DocLink>,            // [`...`] with source Span + parsed target
      pub code_blocks: Vec<DocCodeBlock>, // fenced snippets with modifiers + source Span
      pub hidden: bool,                   // @doc(hidden)
  }

  pub struct FnDoc {
      pub item: Option<Arc<DocBlock>>,
      pub params: Vec<Option<Arc<DocBlock>>>,
      pub return_doc: Option<Arc<DocBlock>>,        // from inline `/// -> R` or `> [!RETURNS]`
      pub return_field_docs: Vec<Option<Arc<DocBlock>>>, // for named tuple returns `-> (a: T, b: U)`
  }

  pub struct DocCodeBlock {
      pub lang: String,                   // "dark", "dil", ...
      pub modifiers: Vec<FenceModifier>,  // Check, Error(Option<String>), Panic(Option<String>), Exit(i32), Abort, Ignore, Setup
      pub code: String,
      pub span: Span,                     // exact span in original .dk file
      pub line_map: LineMap,
  }
  ```
- **`doc/markdown.rs`**:
  - Lightweight scanner (or `pulldown-cmark` if added to workspace, or a small zero-dependency CommonMark/GFM block +
    inline link/callout/fence parser tailored to our `LineMap` span tracking). Keeping span tracking exact is the
    priority so diagnostics and LSP go-to-def land on the exact character inside `///`.
- **`doc/links.rs`**:
  - Parses link targets (`ident`, `a.b.c`, `name(T1, T2)`, `Type: Trait`, `#form`, `op`).
  - Resolves against the item's `ScopeId`, `EntityId` (its own `FnHeader` params + generic binders first!), `Entities`
    (overloads, struct fields, enum variants, `extend` methods, trait conformances), and `SyntaxTable` (`fn.syntax`
    forms).
  - Returns `ResolvedLink`:
    ```rust
    pub enum ResolvedLink {
        Entity(EntityId),
        OverloadSet(Vec<EntityId>),
        Param { owner: EntityId, index: usize },
        GenericParam { owner: EntityId, index: usize },
        Field { owner: EntityId, index: usize },
        Variant { owner: EntityId, index: usize },
        Conformance { ty: EntityId, trait_: EntityId },
        Form(EntityId),
        Module(FileId),
        Unresolved { suggestions: Vec<String> },
    }
    ```
- **`doc/facts.rs`**:
  - Collects compiler-known facts for an `EntityId`: `FnHeader` (`pure`, `noexit`, `unsafe`, `cc`, `export`, `extern`,
    `where`), `Layout` (size/align/field offsets), inferred effects, and `fn.syntax` generated usage line.

### 6.3 Layer 3: Diagnostics (`crates/diagnostics/src/errors.rs` & `crates/frontend/src/report.rs`)

Add dedicated doc diagnostics:
- `DetachedDocComment` (warning): `///` separated from the next item by a blank line or plain comment, with fix-it.
- `MisplacedInnerDoc` (warning): `//!` appearing after declarations in a file.
- `BrokenDocLink` (warning / denyable): unresolved `` [`target`] `` pointing at the exact span inside `///`, with
  did-you-mean suggestions.
- `MissingSafetyDoc` (opt-in lint): public `@unsafe` item without a `> [!SAFETY]` callout.
- `DuplicateReturnDoc` (warning): function has both inline `/// -> R` and a `> [!RETURNS]` callout.
- `InvalidDocAttr` (error): malformed `@doc(...)` arguments or missing `@doc(include = "...")` file.

### 6.4 Layer 4: Doctest runner (`crates/frontend/src/doc/test.rs` & `crates/cli/src/main.rs`)

1. Collect all `DocCodeBlock`s across target files/packages with `lang == "dark"` (or empty lang) and no `Ignore`.
2. Pair any preceding `Setup` block(s) in the same `DocBlock` with each runnable snippet.
3. Synthesize a virtual test file (`<file>:<line>:doctest_<n>.dk`):
   - Prepend `use <pkg>.<mod>.*` for the documented module.
   - Partition top-level declarations (`use`, `::`, `extend`) from executable statements; if no `main :: fn` is defined,
     wrap the executable statements in `main :: fn() { ... }`.
   - Keep a line offset table to remap compiler/VM spans back to the original `///` lines.
4. Compile against the already-loaded `Frontend` workspace (reusing checked stdlib & package units!).
   - For `FenceModifier::Check`: stop after typechecking (`Body` stage).
   - For `FenceModifier::Error(expected)`: assert compilation failed and (if `expected` is `Some(code)`) that `code` was
     reported.
5. Execute runnable doctests:
   - Lower to DIL (`Built`), run `VM_CHECKS` + `VM_LOWER`.
   - Check `dark_lang_dil::vm::isolate::needs_subprocess_module(&built.ctx, &built.module)` (O(1) via `OpFlags` +
     `@noexit` / `fn.pure`):
     - `false` → run in-process via `Vm::call_isolated(&main_sym, &[])`.
     - `true` → run via `isolate::run_isolated(&current_exe, ...)` with default per-doctest timeout (e.g. 10s).
   - Match outcome against expected modifier:
     - Default → expects `Return(_)`.
     - `Panic(sub)` → expects panic error (matching `sub` if given).
     - `Exit(code)` → expects `Exit(code)`.
     - `Abort` → expects `Abort`.
6. Expose via `dark test --doc [filter]` in `crates/cli/src/main.rs`.

### 6.5 Layer 5: LSP & `dark doc` generator (`crates/lsp/` & `crates/cli/`)

- **LSP (`crates/lsp/src/handlers/`)**:
  - `hover.rs`: render signature + compiler-facts badges + `DocBlock` Markdown + `FnDoc.return_doc` (and named-tuple
    return field docs on `res.field`) + `fn.syntax` usage lines.
  - `completion.rs`: attach `DocBlock.summary` to completion items (including named-tuple return fields).
  - `signature_help.rs`: highlight active parameter and show its inline `///` parameter doc from `session.fn_doc`, plus
    `return_doc` in the signature footer.
  - `definition.rs` & `rename.rs`: resolve cursor inside `` [`...`] `` via `DocBlock.links` + `LineMap` so go-to-def
    and rename work seamlessly inside doc comments!
  - `diagnostics.rs`: publish detached-doc and broken-link warnings live as the user edits.
- **`dark doc` (`crates/frontend/src/doc/render.rs` + `crates/cli/src/main.rs`)**:
  - Emit static HTML (with client-side JSON search index, overload groups, trait conformances, type layouts, callout
    styling, and clickable intra-doc links) or Markdown / JSON (`--format html|md|json`).

---

## 7. Phased rollout

1. **Phase 1 — Lexer & Attachment (`common` + `frontend::doc::{extract, model}`)**
   - Add `CommentKind` (`Plain`, `OuterDoc`, `InnerDoc`) in `common::lexer`; fix bare `///` continuation and
     `NoSpaceAfterCommentSlashes`; preserve chunk stitching in `chunks.rs`.
   - Implement lazy span-based `extract.rs` for file (`//!`), item (`///`), parameter, field, variant, and `fn.syntax`
     item docs, plus `@doc(...)` and `DetachedDocComment` warnings.
   - **Gate**: unit tests in `crates/common` and `crates/frontend/tests/doc.rs`; benchmark confirming 0% regression on
     normal `lex` / `parse` / `check` throughput.
2. **Phase 2 — Markdown, Callouts & Intra-Doc Links (`frontend::doc::{markdown, links, facts}`)**
   - Parse summary, GFM callouts, fenced blocks, and `` [`...`] `` links with exact `LineMap` spans.
   - Resolve links across parameters, generic binders, fields, variants, overloads, traits, and `fn.syntax` forms; emit
     `BrokenDocLink` with did-you-mean suggestions.
   - **Gate**: tests covering every link form, overload disambiguation, and exact error spans inside `///`.
3. **Phase 3 — Doctests (`frontend::doc::test` + `cli`)**
   - Implement doctest synthesis, span remapping, and execution via `Vm::call_isolated` + automatic Layer 3 subprocess
     escalation (`needs_subprocess_module` + `--internal-vm-worker`).
   - Support `check`, `error(EXXX)`, `panic`, `exit(N)`, `abort`, `ignore`, and `setup`.
   - **Gate**: `dark test --doc` runs stdlib (`core/*.dk`, `std/*.dk`) doctests in milliseconds, including `exit`/`abort`/
     `panic`/`error(E...)` tests without crashing the runner.
4. **Phase 4 — LSP Integration (`crates/lsp`)**
   - Wire `frontend::doc` into hover, completion, signature help (per-parameter docs!), go-to-definition, rename, and
     live diagnostics.
   - **Gate**: LSP handler tests verifying parameter signature help, hover facts, and rename updating `` [`param`] ``.
5. **Phase 5 — `dark doc` Generator & Reflection (`frontend::doc::render` + `core/meta`)**
   - Static HTML + search index + Markdown/JSON output via `dark doc`.
   - Expose read-only doc metadata to compile-time `meta` code.

---

## 8. Open design questions

1. **Inline hidden lines vs `setup` blocks in doctests**: Is ```` ```dark setup ```` (block-level hidden setup)
   sufficient on its own, or should we also allow a line-level hiding marker inside an example (and if so, what syntax
   since `#` starts `#ir` / `#run` in Dark — e.g. `// hide` or `///` inside a fence)?
2. **Doctest default for bare expressions**: Should a trailing bare expression in a doctest (e.g. `add(2, 3) == 5`)
   require explicit `assert(...)`, or should `// => 5` output assertions be supported too?
3. **Markdown parser dependency**: Write a small focused zero-dependency parser in `crates/frontend/src/doc/markdown.rs`
   (fast, exact `LineMap` byte spans, no new crate) vs pulling in `pulldown-cmark` for full CommonMark HTML rendering in
   Phase 5? (Hybrid: custom span-exact scanner in `frontend` for links/callouts/fences/summary; `pulldown-cmark` only in
   the HTML renderer if needed.)
4. **Detached doc severity**: Warning by default (as proposed) or hard error?
5. **Broken intra-doc links in `dark build` vs `dark doc` / LSP**: Keep `dark build` completely free of doc parsing
   (zero cost), running doc lints in `dark check --doc`, `dark doc`, `dark test --doc`, and LSP?
