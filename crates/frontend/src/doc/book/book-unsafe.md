# Unsafe code

Most programs never need it. A raw pointer `Ptr(T)` carries no ownership, so using one must be inside `unsafe`.

## Pointers

`Ptr.of(x)` points at a variable and `p.*` reads or writes through it.

```dark
use std.io.{ println }
use std.core.ptr.{ Ptr }

main :: fn() {
    value := 41
    p := Ptr.of(value)
    unsafe { p.* = p.* + 1 }
    println(f"{value}")
}
```

```output
42
```

## What needs unsafe

- Reading or writing through a pointer.
- Pointer arithmetic that can leave the object.
- Calling an `@unsafe` or `@import` function.
- Unchecked operations.
