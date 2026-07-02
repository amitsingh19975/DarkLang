# dark-lang diagnostics

The crate provides structured diagnostics with terminal, JSON, LSP, and SARIF output.

## Terminal output

Use `Emitter` with a `LocationConverter` and a `StreamConsumer`. Rendering is configured with
`RendererConfig`; width, tab stops, context lines, message width, character set, and diff style are
all deterministic and can be set per consumer.

## Labels and groups

`begin_annotation` adds independent secondary labels. `begin_group` attaches related children to
the primary label and renders them as one compact tree. For cross-file diagnostics, use
`Label::primary_in`, `Label::secondary_in`, or `DiagnosticBuilder::label_in`.

## Fixes

Fixes support insert, replace, and delete edits. Call `validate_against` before applying a
single-file fix. Source-qualified edits are added with `with_edit_in`; `apply_to_sources` validates
every source before returning an atomically updated map. `Applicability::MachineApplicable`
identifies fixes safe for automatic application.

## Collection and codes

`CollectingConsumer` provides deterministic ordering, duplicate and cascade suppression, error
limits, fatal stopping, `drain`, and `reset`. `DiagnosticCodeRegistry` rejects malformed and
duplicate diagnostic codes.

## Machine output

`MachineConsumer` and the `to_json`, `to_lsp_json`, and `to_sarif_json` helpers produce
`serde_json`-validated output. LSP columns use UTF-16 code units.

## Verification

- `cargo test -p dark-lang-diagnostics`
- `cargo run -p dark-lang-diagnostics --example ui_showcase`
- `cargo run -p dark-lang-diagnostics --release --example diagnostic_bench`
- `cargo fuzz run render` from `crates/diagnostics/fuzz`

