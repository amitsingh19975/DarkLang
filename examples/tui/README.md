# SwiftUI-like TUI Layout (`FromBlock`)

Demonstrates implementing `std.core.literal.FromBlock` on a custom `ViewBuilder` type to build a SwiftUI-style declarative TUI DSL in Dark.

## Highlights

- **Compile-time block rewriting (`FromBlock`)**: `VStack { ... }`, `HStack { ... }`, and `Panel(...) { ... }` accept plain `{ ... }` blocks rewritten at compile time into `ViewBuilder` calls — supporting nested containers, `if`/`else`, `for` loops, and local bindings.
- **2D TUI Layout Engine**: Renders vertical stacks, multi-column horizontal stacks, bordered panels, badges, progress bars, and dividers using `std.term`.

## Run

```bash
cd examples/tui
dark run
```
