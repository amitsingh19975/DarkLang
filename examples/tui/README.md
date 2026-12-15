# Dark TUI Example (`some View` + `FromBlock` + Live Event Loop)

A declarative, SwiftUI-inspired interactive TUI dashboard built in Dark using:

- **Opaque return types (`-> some View`)** for zero-allocation composable components
- **Generic `FromBlock` builders** (`VStack { ... }`, `HStack { ... }`, `Panel { ... }`) that rewrite blocks, `if`/`else`, local bindings, and `for x in items { ... }` loops at compile time into balanced static `TupleView2` / `CondView` / `ForEachView` trees (zero `Vec` boxing, zero dynamic dispatch)
- **Interactive raw-mode event loop** (`std.term.RawMode`, `std.term.pollKey`, alternate screen, flicker-free rendering) with automatic single-frame fallback when stdout/stdin are non-interactive

## Run

```sh
cd examples/tui && dark run
```

## Keybindings (Interactive Terminal)

| Key | Action |
|---|---|
| `↑` / `↓` or `k` / `j` | Select service |
| `Enter` or `r` | Toggle selected service status (`OK` / `WARN`) |
| `a` | Toggle Alerts panel |
| `Space` or `p` | Pause / resume live resource telemetry |
| `q` / `Esc` / `Ctrl-C` | Quit and restore terminal |
