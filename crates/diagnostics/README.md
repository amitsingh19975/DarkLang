# dark-lang diagnostics

Structured diagnostics with terminal, JSON, LSP, and SARIF output.

## Terminal output

Use `Emitter` with a `LocationConverter` and a `StreamConsumer`. Rendering is configured with
`RendererConfig`; width, tab stops, context lines, message width, character set, and diff style are
all deterministic and can be set per consumer.

## Building a diagnostic

`Emitter` opens a `DiagnosticBuilder` at a location: `error`, `warn`, `note`, or `fatal`. Chain
labels/notes/fixes, then finish with `emit` (validates, then hands off to the consumer):

```rust
emitter
    .error(token, "wrong argument count")
    .code("E044")
    .note("callee declared here")
    .emit()?;
```

## Semantic messages

Messages are `AnnotatedString`s. Segments carry a *semantic* role (`TextAnnotation`) rather than a
baked-in color; a `Theme` resolves roles to styles at render time, so terminal output is themeable
while JSON keeps the meaning. Build them with the semantic builder:

```rust
let msg = AnnotatedString::builder()
    .text("expected ")
    .expected("!i32")
    .text(", found ")
    .found("!f32")
    .build();
```

Roles: `plain`, `emphasis`, `strong`, `code`, `expected`, `found`, `identifier`, plus `styled(..)`
as an explicit-`Style` escape hatch. Adjacent segments with the same role merge; empty segments are
dropped. Length has three explicit forms — `byte_len`, `char_len`, `display_width` (terminal
columns). `as_plain` borrows when there is a single segment.

## Labels

One unified label API on the builder (and inside annotation closures). `_at` takes a `Span` (or
`Option<Span>`), `_at_loc` converts a `LocT`, `_relative` resolves against the primary label's span:

```rust
builder
    .warning_at(span, "left value is `!i32`")
    .error_at(other_span, "right value is `!f32`")
    .note_at_loc(token, "declared here")
    .help_relative(offset_span, "insert here");
```

`error_relative` (and friends) never panic: if there is no primary span they record a
`DiagnosticBuildError::MissingPrimarySpan`, surfaced at build time. Push a pre-built label with
`label(Label::error(span, msg))`; for cross-file labels use `Label::primary_in`,
`Label::secondary_in`, or `label_in`.

## Grouped / scoped annotations

Closures replace the old `begin_*`/`end_*` pairs — no bookkeeping to forget. `annotations` adds
independent secondary labels; `group` anchors related children on the primary label and renders
them as one compact tree:

```rust
emitter
    .error(token, "`@add` expects 2 arguments, but 3 were declared")
    .group(|group| {
        group
            .note_at_loc(lhs, "first argument")
            .note_at_loc(rhs, "second argument")
            .error_at_loc(carry, "unexpected third argument")
    })
    .emit()?;
```

Scope methods mirror the builder sugar (`error_at`, `warning_at_loc`, `note_relative`, …), so
annotations read the same inside and outside the closure.

## Validation

`emit` validates before sending; a malformed diagnostic surfaces as
`std::io::ErrorKind::InvalidInput`. For explicit control:

- `try_build() -> Result<Diagnostic, DiagnosticBuildError>`
- `try_emit() -> Result<(), EmitError>` (`EmitError::Build` | `EmitError::Io`)
- `build() -> Diagnostic` finalizes without validation
- `diagnostic()` / `diagnostic_mut()` inspect the in-progress diagnostic

Validation checks: exactly one primary label, any deferred relative-span errors, and — when the
emitter has a registry — that the code is registered.

## Codes

`DiagnosticCodeRegistry` rejects malformed and duplicate codes. Build an emitter with
`Emitter::with_registry(consumer, converter, registry)`; then `.code("E005")` is validated during
`try_build`/`emit` (unknown codes yield `DiagnosticBuildError::UnknownDiagnosticCode`). Without a
registry, `.code(..)` is accepted as-is.

## Fixes

Add suggestions with `fix(one)` / `fixes(iter)`. Fixes support insert, replace, and delete edits
(`Fix::insert`/`replace`/`delete` and their `rel_*` relative variants). Call `validate_against`
before applying a single-file fix. Source-qualified edits are added with `with_edit_in`;
`apply_to_sources` validates every source before returning an atomically updated map.
`Applicability::MachineApplicable` identifies fixes safe for automatic application.

## Collection and machine output

`CollectingConsumer` provides deterministic ordering, duplicate and cascade suppression, error
limits, fatal stopping, `drain`, and `reset`. `MachineConsumer` and the `to_json`, `to_lsp_json`,
and `to_sarif_json` helpers produce `serde_json`-validated output. LSP columns use UTF-16 code
units.

## Verification

- `cargo test -p dark-lang-diagnostics`
- `cargo run -p dark-lang-diagnostics --example ui_showcase`
- `cargo run -p dark-lang-diagnostics --release --example diagnostic_bench`
- `cargo fuzz run render` from `crates/diagnostics/fuzz`
