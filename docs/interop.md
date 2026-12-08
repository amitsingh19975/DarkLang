# Native Multi-Language Interop (`@c`, `@cpp`, `@objc`, `@swift`)

Dark provides direct, zero-boilerplate interoperability with **C**, **C++20**, **Objective-C**, and **Swift 6** directly inside `use` declarations — no hand-written FFI stubs, bindgen build scripts, or separate wrapper projects required.

```dark
c    :: use @c("stdio.h", "math.h", safe = ["sqrt"])
stl  :: use @cpp("<vector>", "<string>", instantiate = ["IntVec = std::vector<int>", "CppString = std::string"])
mtl  :: use @objc("<Foundation/Foundation.h>", "<Metal/Metal.h>", framework = ["Metal", "Foundation"], classes = ["MTLDevice", "MTLBuffer", "NSString"])
sw   :: use @swift("MathKit.swift", safe = ["fib"])
```

Every backend executes imported code seamlessly:
- **DIL VM** (compile-time evaluation & test runner)
- **LLVM ORC JIT** (`dark file.dk --run main`)
- **Standalone native AOT binaries** (`dark file.dk -o out_bin`)

---

## Architecture

Dark uses a unified Clang/LLVM pipeline inspired by Swift's `ClangImporter`:

```text
  use @c / @cpp / @objc / @swift(...)
           │
           ├── (@swift only) swiftc -emit-library -cxx-interoperability-mode=default
           │                 -emit-clang-header-path <Mod>-Swift.h  ──▶  lib<Mod>.dylib
           ▼
  libclang-cpp (in-process C++ shim: crates/clang-import/shim/clang_shim.cpp)
    • Exact target-ABI record layouts (`ASTRecordLayout`)
    • Link symbols (`AsmLabelAttr`, Itanium C++ `MangleContext`)
    • C++ classes, templates, `noexcept`, non-trivial destructors
    • ObjC `@interface`, categories, `@property`, `@protocol`, nullability, ancestors
    • Preprocessor `#define` constants & function-like macros
           │
           ▼
  Dark module synthesis (emit.rs / cpp_emit.rs / objc_emit.rs)
    • Emits a cached synthetic `.dk` module with idiomatic Dark types & traits
    • Compiles thin `extern "C"` trampolines (`-O2 -emit-llvm`) into cached `.bc` bitcode
    • Writes a `.bc.libs` sidecar listing linked dylibs & macOS frameworks
           │
           ▼
  Cross-language LLVM LTO inlining (`LLVMLinkModules2`)
    • ORC JIT and AOT merge `.bc` bitcode directly into Dark's LLVM module
    • C `static inline`, C++ `std::vector` ops, ObjC ARC, and Swift `SWIFT_INLINE_THUNK`
      wrappers inline completely into Dark machine code (zero call overhead!)
```

---

## Safety & Ergonomics Defaults

1. **Unsafe by default**: Every imported foreign function, constructor, destructor, and method is marked `@unsafe`. Calling it outside an `unsafe { ... }` block is a compile-time error.
2. **Selective safe opt-in**:
   - `safe = ["sqrt", "abs", "fib"]` marks audited functions/methods as callable from safe Dark code.
   - `safe = true` opts the entire imported module out of `@unsafe`.
3. **Name prefix stripping**: `strip = ["geom_", "GEOM_"]` strips C/ObjC prefixes from Dark identifiers while preserving the exact native link symbol.
4. **Nullable pointers**: `nullable = true` maps C pointers `T*` / `void*` to `Option(Ptr(T))` / `Option(Ptr(u8))` using Dark's zero-cost null-pointer niche.
5. **Non-colliding standard helpers**: Every imported module exposes `null($T)`, `cstr(s: str) -> Ptr(i8)`, and `fromCStr(p: Ptr(i8)) -> str` (unless shadowed by a header declaration).

---

## 1. C Interop (`use @c(...)`)

Imports standard system headers, local C headers, inline C snippets, and external shared libraries (`.dylib`/`.so`).

```dark
c :: use @c("stdlib.h", "math.h", safe = ["abs", "sqrt"])
use @c("stdlib.h").{ labs }

geom :: use @c(
    "vec2.h",
    include = "examples/c_interop/custom_lib",
    lib = "examples/c_interop/custom_lib/libvec2.dylib",
    strip = ["vec2_"],
    safe = ["len_sq", "dot"],
)
```

### Supported C Features
- **Types**: `@repr(c)` / `@repr(packed)` structs, unions, opaque forward-declared structs (`struct.opaque`), enums, typedefs, fixed-size arrays (`FixedArray`), function pointers (`fn(...) -> R`), `void -> ()`.
- **`static inline` functions**: Automatically compiled to cached `.bc` bitcode and inlined into Dark callers.
- **Preprocessor macros**:
  - Object-like `#define` constants become Dark compile-time constants (`MAGIC :: 42`).
  - Function-like macros (`#define SQR(x) ((x) * (x))`) are translated into Dark `#tokens { ... }.toCode()` compile-time macros.

---

## 2. C++20 Interop (`use @cpp(...)`)

Imports C++20 headers, namespaces, classes, STL templates, and external C++ libraries directly.

```dark
use std.core.index
use std.core.iter
use std.core.slice.{ Slice }
use std.core.str.{ str }

stl :: use @cpp(
    "<vector>",
    "<string>",
    instantiate = [
        "IntVec = std::vector<int>",
        "CppString = std::string",
    ],
)

sumSlice :: fn(xs: Slice(i32)) -> i64 {
    acc := 0i64
    for x in xs { acc += x.to(i64) }
    return acc
}

main :: fn() -> i64 {
    // Stack-allocated RAII `std::vector<int>` — `~std::vector<int>()` runs automatically via `@drop`!
    v := unsafe { stl.IntVec.create() }
    unsafe {
        v.push_back(10)
        v.push_back(20)
        v.push_back(30)
    }
    v[1] = 25                                // safe bounds-checked mutable `Index`
    total := 0i64
    for x in v { total += x.to(i64) }        // native `for` loop via `Shaped + Index`
    if sumSlice(v) != total { return -1 }    // zero-copy implicit `View(Slice(i32))`

    // Stack-allocated RAII `std::string` — `~std::string()` runs automatically via `@drop`!
    s := unsafe { stl.CppString.fromStr("Hello C++20!") }
    return total + s.asStr().len().to(i64)   // zero-copy `asStr()` + `View(str)`
}
```

### Supported C++20 Features
- **Namespaces & Overloads**: `namespace = "demo"` (or `ns = ["a", "b"]`) promotes namespace members to module top-level. Overloaded C++ functions and methods map directly onto Dark's native function overloading (with direct Itanium-mangled symbol calls when `noexcept` / `extern "C"`).
- **Classes, Layout, & Virtual Inheritance**:
  - Trivially copyable standard-layout structs (`struct Vec3 { double x, y, z; }`) expose direct `@repr(c)` fields.
  - Non-trivial/encapsulated classes use exact `ASTRecordLayout` size & alignment (`@repr(c) struct { raw: FixedArray(...) }`).
  - Public constructors emit `create(...) -> T` (stack RAII), `new(...) -> Ptr(T)` (heap `new T`), and `init(slot: Ptr(T), ...)` (placement-new).
  - Public destructors emit `delete(inout self)`, `destroy(slot: Ptr(T))`, and — when `hasNonTrivialDestructor()` is true — **automatic `@drop`** (`drop :: fn(move self)` calling `~T()` at last use / scope exit).
  - References: `const T&` maps to `in T`, mutable `T&` maps to `inout T`, and `T&` returns map to `Ptr(T)`.
- **Templates**: `instantiate = ["IntVec = std::vector<int>", "Box<int>"]` instantiates concrete specializations cleanly through Clang.
- **Exception Handling (`noexcept`-aware)**:
  - **Default (`exceptions = false`)**: `noexcept` functions have zero exception overhead; non-`noexcept` trampolines catch `std::exception`, print `e.what()` to stderr, and call `std::abort()` cleanly instead of UB-unwinding through Dark frames.
  - **Result mode (`exceptions = true`)**: `noexcept` functions still return `T` directly, while non-`noexcept` functions/methods/constructors return **`Result(T, str)`** (calling `mem.forget(move ret_val)` on a throwing constructor so `@drop` is never invoked on uninitialized storage).
- **Automatic Contiguous Container Synthesis**: Any C++ class exposing 0-arg `data() -> T*` and 0-arg `size() -> Int` (`std::vector`, `std::string`, `std::array`, `std::span`, `std::string_view`, or custom containers) automatically receives:
  - `len(in self) -> usize` and `isEmpty(in self) -> bool`
  - `asSlice(in self) -> Slice(T)` (guards empty `data() == nullptr` with `Slice(T).empty()`)
  - `extend T: Index` (read+mut `$m self -> m Elem` when `data()` returns non-const `T*`, read-only `in self -> in Elem` otherwise)
  - `extend T: Shaped` (`Rank :: 1`), automatically unlocking **`for x in v`** via `std.core.iter`
  - `extend T: View(Slice(Elem))` for zero-copy implicit coercion into Dark slice parameters
  - For `i8`/`u8` containers: `asStr(in self) -> str`, `extend T: View(str)`, and `fromStr(s: str)` when a `(const char*, size_t)` constructor exists.

---

## 3. Objective-C Interop (`use @objc(...)`)

Imports macOS Apple Frameworks (`Foundation`, `Metal`, `AppKit`, `CoreGraphics`, etc.) and custom `.m`/`.h` Objective-C libraries with automatic ARC memory management.

```dark
mtl :: use @objc(
    "<Foundation/Foundation.h>",
    "<Metal/Metal.h>",
    framework = ["Metal", "Foundation"],
    classes = ["MTLDevice", "MTLBuffer", "NSString"],
)

main :: fn() -> i64 {
    match unsafe { mtl.MTLCreateSystemDefaultDevice() } {
        .some(dev) => {
            gpu_name := unsafe { dev.name() } // `NSString` with automatic ARC `@drop`
            match unsafe { dev.newBufferWithLength_options(64u64, 0u64) } {
                .some(buf) => return unsafe { buf.length().to(i64) } + gpu_name.asStr().len().to(i64),
                .none => return 0,
            }
        },
        .none => return 0,
    }
}
```

### Supported Objective-C Features
- **Automatic ARC → Dark `@drop`**:
  - Trampolines compile with `-fobjc-arc` inside `@autoreleasepool { ... }` and transfer `+1` retained ownership to Dark (`(__bridge_retained void *)`).
  - Every imported ObjC class and protocol handle is a 1-pointer `@repr(c)` handle whose `@drop` automatically calls `objc_release`, with `.retain()` for cloning strong references, `.asId()` for type-erased `ObjCId`, and `@unsafe T.fromId(id)` for downcasting.
- **Classes, Categories, Properties, & Protocols**:
  - Extracts `@interface` classes (including categories such as `NSString(NSStringExtensionMethods)` and implicit `@property` getters/setters), `@protocol` interfaces (`id<MTLDevice>`, `id<MTLBuffer>`), `NS_ENUM`/`NS_OPTIONS`, and C structs/functions (`CGRect`, `MTLCreateSystemDefaultDevice`).
  - Suppresses `NS_UNAVAILABLE` overrides (such as `-[NSWindow initWithCoder:]`).
  - Multi-part selectors map losslessly to `_`-joined Dark method names (e.g. `newBufferWithLength:options:` → `newBufferWithLength_options`).
- **Nullability & Exceptions**:
  - `_Nonnull` ObjC object returns map directly to `T`; `_Nullable` / unspecified returns map to `Option(T)`.
  - `exceptions = true` catches `NSException` (e.g. `NSRangeException`) inside `@try / @catch` and returns Dark `Result(T, str)`.
- **Implicit Inheritance Upcasting & Cocoa Ergonomics**:
  - Synthesizes `extend SubClass: View(Ancestor)` across the ObjC superclass chain (so `NSImageView` coerces implicitly to `NSView`, and `NSBitmapImageRep` coerces to `NSImageRep`).
  - `NSString` automatically gains `NSString.fromStr(s: str)`, `s.asStr() -> str`, and `View(str)`.
  - `count`-bearing collections (`NSArray`, `NSMutableArray`, `NSDictionary`, `NSSet`) automatically gain `len() -> usize` and `isEmpty() -> bool`.
- **Framework Linking**: `framework = ["AppKit", "Foundation", "CoreGraphics"]` automatically resolves macOS frameworks across DIL VM (`dlopen`), ORC JIT, and AOT (`-framework ... -lobjc`).

---

## 4. Swift 6 Interop (`use @swift(...)`)

Imports Apple Swift 6 modules directly from `.swift` files, inline Swift snippets, or pre-built `-Swift.h` headers via Swift's official C++ interoperability (`-cxx-interoperability-mode=default`).

```dark
sw :: use @swift("examples/swift_interop/MathKit.swift", safe = ["fib"])

main :: fn() -> i64 {
    f10 := sw.fib(10)                                 // safe Swift free function
    v := unsafe { sw.Vec2.init(3.0, 4.0) }            // Swift value-type struct (`@drop`)
    c := unsafe { sw.Counter.init(10) }               // Swift reference-type class (ARC `@drop`)
    unsafe { c.add(15) }
    who := unsafe { sw.SwiftString.fromStr("Dark") }  // real `swift::String`
    msg := unsafe { sw.greet(who) }
    return f10 + unsafe { c.get() } + msg.len().to(i64)
}
```

### Three Input Modes
1. **`.swift` source files**: `use @swift("path/to/MyMod.swift", module = "MyMod")` — Dark invokes `swiftc -emit-library -parse-as-library -O -cxx-interoperability-mode=default -emit-clang-header-path` automatically and caches the generated `.dylib` + `-Swift.h` by content hash.
2. **Inline Swift code**: `use @swift(module = "MyMod", code = "public func add(_ a: Int64, _ b: Int64) -> Int64 { a + b }")`.
3. **Pre-built Swift library**: `use @swift("MyMod-Swift.h", lib = "path/to/libMyMod.dylib", module = "MyMod")`.

### Supported Swift Features
- **Direct `swiftcc` LTO Calls**: `swiftc` emits `SWIFT_INLINE_THUNK` C++ wrappers calling `$s...` with `SWIFT_CALL`; LLVM LTO inlines the thunks straight into Dark machine code.
- **Automatic Swift ARC & ValueWitnessTable `@drop`**:
  - Swift `class` types (`RefCountedClass`) automatically run `swift_release` and invoke Swift `deinit` when dropped in Dark.
  - Swift `struct` types automatically run Swift's ValueWitnessTable `destroy` via `@drop`.
- **Swift `static init(...)` Constructors**: Exposed directly on Swift structs and classes (`sw.Vec2.init(3.0, 4.0)`, `sw.Counter.init(10)`).
- **`SwiftString` (`swift::String`) Ergonomics**: Automatically exposed on every `@swift(...)` module with `SwiftString.fromStr(s: str)`, `len()`, `isEmpty()`, `eqStr(other: str)`, `copyBytes(dst, cap)`, plus Swift's native `lowercased()`, `uppercased()`, `hasPrefix()`, `hasSuffix()`, and `getCount()`.
- **Framework Support**: Pass `framework = ["AppKit", "SwiftUI", "Foundation"]` to build SwiftUI / AppKit UIs driven directly from Dark!

---

## Option Reference

All four attributes (`@c`, `@cpp`, `@objc`, `@swift`) share one consistent named-argument syntax:

| Option | Aliases | Applies To | Description |
| :--- | :--- | :--- | :--- |
| Positional strings | — | All | Header paths (`"stdio.h"`, `"<vector>"`, `"<AppKit/AppKit.h>"`) or `.swift` source paths |
| `header = "..."` | `code` | All | Inline C, C++, Objective-C, or Swift source snippet (single string or string array) |
| `include = "..."` | `inc` | All | Additional `-I` header search directories (string or array) |
| `define = "K=V"` | `def` | All | Additional `-D` preprocessor macro definitions |
| `lib = "..."` | `library` | All | Native library name (`"sqlite3"`, `"z"`) or `.dylib`/`.so` path |
| `safe = true \| [...]` | — | All | Mark all or specific named functions/methods as safe (non-`@unsafe`) |
| `strip = [...]` | `prefix` | All | Identifier prefixes to strip from Dark names (preserving ABI link symbols) |
| `nullable = true` | — | All | Map C pointers to `Option(Ptr(T))` instead of non-null `Ptr(T)` |
| `namespace = "..."` | `ns` | `@cpp`, `@swift` | C++/Swift namespace(s) whose declarations are promoted to module top-level |
| `instantiate = [...]` | `templates`, `template` | `@cpp`, `@swift` | Explicit C++ template instantiations (`["IntVec = std::vector<int>"]`) |
| `std = "c++20"` | — | `@c`, `@cpp` | Language standard override (defaults: `c11`, `c++20`) |
| `exceptions = true` | `catch` | `@cpp`, `@objc`, `@swift` | Catch C++ `std::exception` / ObjC `NSException` and return Dark `Result(T, str)` |
| `framework = [...]` | `frameworks` | `@objc`, `@swift`, `@cpp` | macOS frameworks to link and expose (`"Foundation"`, `"Metal"`, `"AppKit"`, `"SwiftUI"`) |
| `classes = [...]` | `class`, `protocols`, `protocol` | `@objc` | Specific ObjC `@interface` / `@protocol` names to import from umbrella system frameworks |
| `module = "..."` | `mod` | `@swift` | Swift module name (defaults to `.swift` filename stem or `"DarkSwiftMod"`) |

---

## Examples & Tests

### Runnable Examples
- **C**: [examples/c_interop/](../examples/c_interop/) (`sqlite_demo.dk`, `zlib_demo.dk`, `custom_lib/`)
- **C++20**: [examples/cpp_interop/](../examples/cpp_interop/) (`stl_vector_demo.dk` — RAII `std::vector<int>` + `std::string` with `v[i] = x`, `for x in v`, `View(Slice(i32))`, `View(str)`)
- **Objective-C**: [examples/objc_interop/](../examples/objc_interop/)
  - `metal_foundation_demo.dk` — Foundation + real Apple Metal GPU (`MTLCreateSystemDefaultDevice`, `MTLBuffer`)
  - `appkit_mandelbrot_window.dk` — visual native macOS Cocoa `NSWindow` rendering an 800×600 Mandelbrot fractal in pure Dark
- **Swift 6**: [examples/swift_interop/](../examples/swift_interop/)
  - `swift_demo.dk` + `MathKit.swift` — Swift `struct`, `class` ARC `@drop`, `fib`, `SwiftString`
  - `swift_julia_window.dk` + `SwiftJuliaUI.swift` — visual Dark + **SwiftUI** native macOS window rendering an 800×600 Julia fractal

### Test Suites
```sh
cargo test -p dark-lang-clang-import
cargo test -p dark-lang-frontend --test c_import --test cpp_import --test objc_import --test swift_import
```
