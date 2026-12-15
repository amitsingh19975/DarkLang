# SwiftUI-like TUI Layout (`some View` + `FromBlock`)

Demonstrates implementing `std.core.literal.FromBlock` on a generic `ViewBox($C)` wrapper together with opaque `-> some View` return types to build a zero-`Vec`, statically typed SwiftUI-style declarative TUI DSL in Dark.

## Highlights

- **Zero-`Vec` static view tree**: `FromBlock` rewrites `{ ... }` blocks at compile time into nested `TupleView2` / `CondView` values — zero heap allocations and zero dynamic dispatch for the view hierarchy.
- **Opaque `-> some View` components**: reusable components like `headerPanel() -> some View` and `alertsSection(showAlerts) -> some View` hide the concrete nested generic type while keeping full monomorphic specialization.
- **2D TUI Layout Engine**: Renders `VStack`, multi-column `HStack`, bordered `Panel`, `ForEach`, `Badge`, `ProgressBar`, and `Divider` using `std.term`.

## Run

```bash
cd examples/tui
dark run
```
