# Arrays, slices and tensors

## Fixed arrays

`FixedArray(T, N)` holds exactly `N` values.

```dark
use std.io.{ println }

main :: fn() {
    a: FixedArray(i64, 3) = [1, 2, 3]
    println(f"{a[0]} {a[2]} of {a.len()}")
}
```

```output
1 3 of 3
```

## Array literals

The type expected picks the container: a fixed array, a slice, a [`Vec`](book-collections.html) or a tensor. A repeat form (`[0; 4]`) is designed but not built.

```dark
use std.io.{ println }

main :: fn() {
    a := [1, 2, 3]
    b: FixedArray(i64, 4) = [0, 0, 0, 0]
    c: Vec(i64) = [7, 8]
    println(f"{a} {b} {c.len()}")
}
```

```output
[1, 2, 3] [0, 0, 0, 0] 2
```

A fixed array of plain data is itself plain data. Indexing is checked, and `a[i] = v` changes an element.

## Slices

`Slice(T)` is a view of a run of values owned by something else. A function that takes a slice accepts arrays of any length.

```dark
use std.io.{ println }

sum :: fn(xs: Slice(i64)) -> i64 {
    total := 0i64
    for x in xs { total += x }
    return total
}

main :: fn() {
    a: FixedArray(i64, 3) = [1, 2, 3]
    b: FixedArray(i64, 4) = [4, 5, 6, 7]
    println(f"{sum(a)} {sum(b)}")
}
```

```output
6 22
```

## Sub-slices

A range in the brackets gives a view of part of an array or a slice: `a[1..3]`, `a[..=1]`, `a[2..]` and `a[..]`.

```dark
use std.io.{ println }

main :: fn() {
    a := [10i64, 20, 30, 40, 50]
    println(f"{a[1..4]}")
    println(f"{a[..=1]} {a[3..]} {a[..].len()}")
}
```

```output
[20, 30, 40]
[10, 20] [40, 50] 5
```

A slice borrows its owner, so the owner cannot be changed while the slice is still used.

## Changing through a slice

An `inout` slice may write.

```dark
use std.io.{ println }

double :: fn(xs: inout Slice(i64)) {
    for i in 0usize..xs.len() { xs[i] *= 2 }
}

main :: fn() {
    a := [1i64, 2, 3]
    double(&a)
    println(f"{a}")
}
```

```output
[2, 4, 6]
```

## Growable arrays

A [`Vec(T)`](book-collections.html) owns memory on the heap and grows. A literal makes one where that type is expected.

```dark
use std.io.{ println }

main :: fn() {
    xs: Vec(i64) = [3, 1, 2]
    xs.push(9)
    println(f"{xs.len()} {xs[3]}")
    total := 0i64
    for x in xs { total += x }
    println(f"{total}")
}
```

```output
4 9
15
```

## Tensors

A tensor is an owned block of numbers with several dimensions, written `Tensor(T, [rows, columns])`. `DYN` stands for a dimension known only at run time.

```dark
use std.io.{ println }
use std.tensor.{ Tensor }

main :: fn() {
    t: Tensor(f32, [2, 3]) = [[1, 2, 3], [4, 5, 6]]
    println(f"{t[1, 2]}")
    z := Tensor(f32, [DYN, 4]).filled(1.5, 2)
    println(f"{z[1, 3]}")
}
```

```output
6
1.5
```

An integer index drops a dimension and a range keeps it. A slice of a tensor is a view; `.copy()` makes an owned value.

## Out of bounds

An index is checked.

```dark panic
at :: fn(xs: Slice(i64), i: usize) -> i64 = xs[i]

main :: fn() {
    a: FixedArray(i64, 2) = [1, 2]
    n := at(a, 5)
}
```

```output
panic: assertion failed: index out of bounds (`i < self.len()`) [lhs = 5, rhs =
       2]
     ├─[core/slice.dk:430:16]
     │
 430 |         assert(i < self.len(), "index out of bounds")
     ┆                ~^^^╰── 2 ───╯
     ┆                1
     │
     ├─1  lhs = 5
     │
     ╰─2  rhs = 2
```

## SIMD vectors

Types such as `i32x4` and `f32x8` work on several lanes at once.

```dark
use std.io.{ println }

main :: fn() {
    a := i32x4.iota()            // 0, 1, 2, 3
    b := a + a
    println(f"{b.get(3)}")
}
```

```output
6
```
