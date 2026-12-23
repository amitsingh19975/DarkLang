# Vectors (SIMD)

A vector holds several lanes of one number type and works on all of them at once. `f32x4`, `i32x4` and `u8x16` are fixed sizes; `Simd(T, .fixed(N))` is the general form, and `Simd(T)` alone takes the hardware's own width.

## Making and using vectors

```dark
use std.io.{ println }

main :: fn() {
    a := f32x4.splat(2.0)
    b := a + a
    println(f"{b.reduceAdd()}")

    n := i32x4.fromArray([1, 2, 3, 4])
    parts := n.toArray()
    println(f"{parts[3]} {n.reduceAdd()} {n.reduceMul()}")
}
```

```output
16
4 10 24
```

## Comparing lanes

`.==`, `.!=`, `.<`, `.<=`, `.>` and `.>=` compare lane by lane and give a mask. `==` asks whether every lane is equal.

```dark
use std.io.{ println }

main :: fn() {
    n := i32x4.fromArray([1, 2, 3, 4])
    small := n .< 3
    println(f"{small.any()} {small.all()} {small.countOnes()}")
    println(f"{small.select(n, i32x4.splat(0)).reduceAdd()}")
}
```

```output
true false 2
3
```

## Width chosen by size

```dark
use std.io.{ println }
use std.core.simd.{ Simd }

main :: fn() {
    wide: Simd(f32, .fixed(8)) = .splat(1.0)
    println(f"{wide.reduceAdd()}")
}
```

```output
8
```

`Simd(T)` with no width is scalable: its size is known only while running (`V.lanes()`), so it cannot be a field of a `@repr(c)` struct or an element of a `Vec`.
