# Swift Interop Examples (`use @swift(...)`)

Imports Apple Swift 6 modules directly from `.swift` files, inline `code = "..."` snippets, or pre-built `-Swift.h` headers via `swiftc -emit-library -cxx-interoperability-mode=default -emit-clang-header-path`, routed through Dark's Clang C++20 `.bc` LTO inlining pipeline with automatic Swift ARC (`swift_release`) & ValueWitnessTable `@drop`, `SwiftString` helpers (`fromStr`, `len`, `eqStr`, `copyBytes`), and macOS framework linking.

## 1. Headless Swift 6 Module (`swift_demo.dk` + `MathKit.swift`)

Calls Swift free functions (`fib`), Swift `struct Vec2` (`static init`, methods, ValueWitnessTable `@drop`), Swift `class Counter` (ARC `@drop`), and Swift `String` (`greet(_:)`) directly from Dark.

```sh
# ORC JIT
cargo run --bin dark -- examples/swift_interop/swift_demo.dk --run main

# Standalone AOT binary
cargo run --bin dark -- examples/swift_interop/swift_demo.dk -o /tmp/swift_demo && /tmp/swift_demo
```

Expected result: `180` (`55` from `fib(10)` + `100` from `Vec2.scaled(2).lengthSq()` + `25` from `Counter`).

## 2. Visual Dark + SwiftUI Window (`swift_julia_window.dk` + `SwiftJuliaUI.swift`)

Computes an 800×600 smooth-colored Julia set fractal (`c = -0.8 + 0.156i`) in pure Dark and passes the RGBA8 pixel buffer directly into a native macOS **SwiftUI** window (`NSHostingView` + `NSWindow`) written in `SwiftJuliaUI.swift`.

```sh
# Standalone native macOS GUI executable
cargo run --bin dark -- examples/swift_interop/swift_julia_window.dk -o /tmp/dark_swiftui_julia && /tmp/dark_swiftui_julia

# Or via ORC JIT
cargo run --bin dark -- examples/swift_interop/swift_julia_window.dk --run main
```
