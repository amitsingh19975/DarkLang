# Objective-C Interop Examples (`use @objc(...)`)

Imports Objective-C headers and macOS Apple Frameworks directly through Dark's Clang Objective-C AST shim — supporting `@interface` classes, categories, `@property` accessors, `@protocol` interfaces (`id<MTLDevice>`, `id<MTLBuffer>`), `NS_ENUM`/`NS_OPTIONS`, C structs & functions, automatic ARC (`-fobjc-arc`) lifecycle bridged to Dark `@drop` (`objc_release`) + `.retain()`, `NSException` catching (`exceptions = true` -> `Result(T, str)`), and ergonomic `NSString` (`fromStr`, `asStr`, `View(str)`) & `NSArray` (`len`, `isEmpty`) synthesis.

## Foundation + Metal GPU (`metal_foundation_demo.dk`)

Uses Apple's `Foundation.framework` (`NSString`, `NSMutableArray`, `NSNumber`) and `Metal.framework` (`MTLCreateSystemDefaultDevice`, `id<MTLDevice>`, `id<MTLBuffer>`) directly from Dark with automatic ARC memory management.

```sh
# ORC JIT
cargo run --bin dark -- examples/objc_interop/metal_foundation_demo.dk --run main

# Standalone AOT binary
cargo run --bin dark -- examples/objc_interop/metal_foundation_demo.dk -o /tmp/metal_demo && /tmp/metal_demo
```

Expected result: `100` (`42` from `NSMutableArray`/`NSNumber` + `58` from `MTLBuffer` shared GPU memory).

## Visual AppKit Mandelbrot Window (`appkit_mandelbrot_window.dk`)

Renders a smooth-colored 800×600 Mandelbrot fractal in pure Dark directly into an Objective-C `NSBitmapImageRep`, wraps it in an `NSImage` + `NSImageView` (using automatic Objective-C ancestor `View(...)` upcasting for `NSBitmapImageRep -> NSImageRep` and `NSImageView -> NSView`), and displays it in a real native macOS Cocoa `NSWindow`.

```sh
# Run directly via ORC JIT
cargo run --bin dark -- examples/objc_interop/appkit_mandelbrot_window.dk --run main

# Or compile to a standalone native macOS GUI executable
cargo run --bin dark -- examples/objc_interop/appkit_mandelbrot_window.dk -o /tmp/dark_mandelbrot && /tmp/dark_mandelbrot
```
