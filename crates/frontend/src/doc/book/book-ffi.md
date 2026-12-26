# Calling other languages

Dark reads another language's own declarations and makes a module of them. There are no bindings to write.

```dark ignore
c    :: use @c("zlib.h", lib = "z")
stl  :: use @cpp("<vector>", instantiate = ["IntVec = std::vector<int>"])
mtl  :: use @objc("<Metal/Metal.h>", framework = "Metal", classes = ["MTLDevice"])
sw   :: use @swift("MathKit.swift")
py   :: use @python("stats_helper.py")
```

A call across the boundary is `unsafe`, because the compiler cannot check what happens on the other side. The complete programs this chapter quotes are in `examples/`.

## What `@c(...)` and its relatives accept

There are five imports: `@c`, `@cpp`, `@objc`, `@swift` and `@python` (or `@py`). Each takes **strings** first, then **named options**. It is written after `use`, either as a module or picking names:

```dark ignore
c :: use @c("stdlib.h", "math.h")
use @c("stdlib.h").{ labs }
```

The strings are what to import: header names for C, C++ and Objective-C, a `.swift` file or `-Swift.h` header for Swift, a module name or a `.py` file for Python. A local header is looked for next to the importing file.

| Option | Takes | Meant for | Effect |
|---|---|---|---|
| `header`, `code` | string or list | all | source written in place, instead of or beside a file |
| `include`, `inc` | string or list | all | more folders to search |
| `define`, `def` | string or list | C family | preprocessor definitions, `"K=7"` |
| `lib`, `library` | string | all | the library to link, a name or a path |
| `framework`, `frameworks` | string or list | Objective-C, Swift, C++ | macOS frameworks |
| `safe` | `true`, `false`, name or list | all | which functions need no `unsafe` |
| `strip`, `prefix` | string or list | C family | prefixes removed from the Dark names, the link names stay |
| `nullable` | `true`, `false` | C family | pointers become `Option(Ptr(T))` |
| `namespace`, `ns` | string or list | C++, Swift | members promoted to the top of the module |
| `instantiate`, `templates`, `template` | string or list | C++, Swift | templates to make, `"IntVec = std::vector<int>"` |
| `std` | string | C, C++ | `"c11"` (default), `"c++20"` (default), ... |
| `exceptions`, `catch` | `true`, `false` | C++, Objective-C, Swift, Python | a throwing call returns `Result(T, str)` |
| `classes`, `class`, `protocols`, `protocol` | string or list | Objective-C | which classes to take from a framework |
| `module`, `mod` | string | Swift, Python | the module's name |

What is refused: an option that does not exist, a value of the wrong kind, an argument that is not a string, and an import other than these five.

```dark error(E361)
c :: use @c("stdlib.h", lbi = "m")

main :: fn() {}
```

An option meant for another language is accepted and does nothing, so `classes` on a C import has no effect.

## C

The example of `examples/c_interop/zlib_demo.dk` imports two headers, and opts one function out of `unsafe`:

```dark ignore
c :: use @c("stdio.h")
z :: use @c("zlib.h", lib = "z", safe = ["compressBound"])

main :: fn() -> i64 ! str {
    input := "dark-lang + clang-import + zlib compression round-trip!"
    src_len := input.len().to(u64)
    bound := z.compressBound(src_len)          // listed in `safe`
    compressed := mem.zeroInit(FixedArray(u8, 256))
    comp_len := 256u64
    unsafe {
        src := input.asBytes().asPtr()
        dst := Ptr.of(compressed).cast(u8)
        if z.compress(dst, Ptr.of(comp_len), src, src_len) != z.Z_OK {
            return .err("compress failed")
        }
    }
    return .ok(comp_len.to(i64))
}
```

`examples/c_interop/sqlite_demo.dk` shortens the names and treats pointers that may be null as such:

```dark ignore
sql :: use @c("sqlite3.h", lib = "sqlite3", strip = ["sqlite3_", "SQLITE_"], nullable = true)

db: Option(Ptr(sql.sqlite3)) = sql.null(sql.sqlite3)
rc := sql.open(.some(sql.cstr(":memory:\0")), .some(Ptr.of(db)))
if rc != sql.OK { return .err("could not open an in-memory database") }
```

A header can also be written in place, which is convenient for a few lines:

```dark
use std.io.{ println }

c :: use @c(header = "
    #define LIMIT 100
    #define SQR(x) ((x) * (x))
    enum color { RED, GREEN = 5 };
    struct point { int x; int y; };
    static inline int sum(struct point p) { return p.x + p.y; }
    static inline int apply(int (*f)(int), int x) { return f(x); }
", safe = true)

double :: fn(x: i32) -> i32 = x * 2

main :: fn() {
    n: i32 = 7
    squared := c.SQR(n)
    println(f"{c.LIMIT} {squared} {c.GREEN}")
    println(f"{c.sum(c.point.{ x = 1, y = 2 })} {c.apply(double, 4)}")
}
```

```output
100 49 5
3 8
```

| In the header | In Dark |
|---|---|
| a function, including `static inline` | a function |
| `#define N 42`, `#define S "text"` | a constant |
| `#define F(x) ...` | a compile-time macro. Bind its result to a name before printing it |
| `struct`, `union`, `enum`, `typedef` | the same, a union's fields being `unsafe` to read |
| a struct declared but not defined | an opaque type, used through pointers |
| a fixed array, a function pointer | `FixedArray(T, N)`, `fn(A) -> R` |
| `T*`, `void*` | `Ptr(T)`, `Ptr(u8)`, or an `Option` of one with `nullable` |

Every imported module also has `null(T)`, `cstr(s)` to pass a `str` to C, and `fromCStr(p)` to come back. `cstr` is `unsafe` like the rest.

**Not imported:** variadic functions such as `printf`, global variables, and the separate bit fields of a `struct`. Declare the first by hand with `@import` if you need it.

## C++

`examples/cpp_interop/stl_vector_demo.dk` instantiates two templates. Their destructors run by themselves, and a `std::vector` works with `for`, indexing and a `Slice` parameter:

```dark ignore
stl :: use @cpp(
    "<vector>",
    "<string>",
    instantiate = ["IntVec = std::vector<int>", "CppString = std::string"],
)

v := unsafe { stl.IntVec.create() }
unsafe { v.push_back(10) }
for x in v { println(f"{x}") }
s := unsafe { stl.CppString.fromStr("Hello C++20!") }
println(s.asStr())
```

With `exceptions = true`, a call that may throw returns a `Result`. Without it, an exception ends the program with its message.

## Objective-C

`examples/objc_interop/metal_foundation_demo.dk` uses Foundation and the GPU. Name the classes wanted out of a large framework. Objects are reference counted for you, and a method name of several parts joins them with `_`:

```dark ignore
mtl :: use @objc(
    "<Foundation/Foundation.h>",
    "<Metal/Metal.h>",
    framework = ["Metal", "Foundation"],
    classes = ["MTLDevice", "MTLBuffer", "NSString"],
)

greeting := unsafe { mtl.NSString.fromStr("Foundation + Metal") }
match unsafe { mtl.MTLCreateSystemDefaultDevice() } {
    .some(dev) => {
        buf := unsafe { dev.newBufferWithLength_options(64u64, 0u64) }
    },
    .none => println("no GPU"),
}
```

A method that may return `nil` gives an `Option`.

## Swift

`examples/swift_interop/swift_demo.dk` compiles `MathKit.swift` next to it and imports what is `public`:

```dark ignore
sw :: use @swift("MathKit.swift", safe = ["fib"])

f10 := sw.fib(10)
v := unsafe { sw.Vec2.init(3.0, 4.0) }
lengthSq := unsafe { v.scaled(2.0).lengthSq() }
```

Compiling Swift runs your own code through `swiftc`, so it happens when a program is built, not when a file is only checked.

## Python

`examples/python_interop/python_demo.dk` embeds Python. A function with type annotations becomes a typed Dark function; anything else comes back as a `PyObj`:

```python
def add(a: int, b: int) -> int:
    return a + b

def make_wave_bytes(count: int):
    return bytearray(int(127.5 + 127.5 * math.sin(i * 0.4)) for i in range(count))
```

```dark ignore
py     :: use @python("stats_helper.py", safe = ["add"])
pymath :: use @python("math")

sum := py.add(18, 24)                            // typed, and listed in `safe`
wave := unsafe { py.make_wave_bytes(16) }        // a PyObj, released by itself
match unsafe { wave.buffer() } {                 // its bytes, without a copy
    .ok(buf) => println(f"{buf.asBytes().len()}"),
    .err(e) => println(e),
}
```

The annotations understood are `int`, `float`, `bool`, `str` and `None`. With `exceptions = true` a typed function returns `Result(T, str)`.

## Being called from C

`examples/export_to_c/darkmath.dk` gives functions plain names and a C layout to a struct:

```dark ignore
@repr(c)
DarkVec2 :: struct { x: f64, y: f64 }

@export("dark_add", cc = .c)
darkAdd :: fn(a: i64, b: i64) -> i64 = a + b
```

```bash
dark examples/export_to_c/darkmath.dk --emit-dylib libdarkmath.dylib --emit-header darkmath.h
```

The header declares the struct and the functions, and `main.c` in the same folder calls them like any C library.

## Declaring one function by hand

`@import` declares a single foreign function without a header, after naming its library:

```dark
use std.io.{ println }

libc :: @library("c")

@import(libc, name = "abs", cc = .c)
cabs :: fn(n: i32) -> i32

main :: fn() {
    result := unsafe { cabs(-5) }
    println(f"{result}")
}
```

```output
5
```

## Several declarations at once

An `@import` or `@export` before `{ }` applies to every function in the block, so a library and a calling convention are written once. `.c` on its own is short for `cc = .c`, inside a block or out of it.

```dark
use std.io.{ println }

libc :: @library("c")

@import(libc, .c) {
    abs :: fn(n: i32) -> i32

    @import(name = "labs")
    wideAbs :: fn(n: i64) -> i64
}

@export(.c) {
    @export("dark_twice")
    twice :: fn(a: i32) -> i32 = a * 2
}

main :: fn() {
    println(f"{twice(unsafe { abs(-5) })}")
}
```

```output
10
```

- A function can add to the block: its own symbol name, or its own library.
- A symbol is the name you write. Add `naming = .snake` to import `fdRead` as `fd_read`; a `name` on a function still wins.
- It can't name a different calling convention from the block's. Move it out of the block instead.
- The block holds only functions, and other attributes such as `@private` go on each function.
