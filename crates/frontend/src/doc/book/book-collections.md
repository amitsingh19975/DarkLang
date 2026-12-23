# Collections

`Vec`, `Dict` and `String` need no import. `Set`, `Deque` and `BinaryHeap` come from `std.collections`.

## Vec

```dark
use std.io.{ println }

main :: fn() {
    numbers := Vec(i64).new()
    numbers.push(30)
    numbers.push(10)
    numbers.push(20)
    numbers.sort()
    for n in numbers { println(f"{n}") }
    println(f"{numbers.len()} items, last {numbers.get(2) ?? 0}")
}
```

```output
10
20
30
3 items, last 30
```

## Changing elements

```dark
use std.io.{ println }

main :: fn() {
    xs := Vec(i64).new()
    xs.push(1)
    xs.push(2)
    for inout x in xs { x *= 10 }
    for x in xs { println(f"{x}") }
}
```

```output
10
20
```

## Dict

A literal of `key: value` pairs makes a `Dict`, and `[:]` is an empty one.

```dark
use std.io.{ println }
use std.collections.dict.{ Dict }

main :: fn() {
    ages: Dict(str, i64) = ["ann": 31, "bo": 27]
    empty: Dict(str, i64) = [:]
    println(f"{ages.get("ann") ?? 0} {ages.len()} {empty.len()}")
}
```

```output
31 2 0
```


```dark
use std.io.{ println }

main :: fn() {
    ages := Dict(str, i64).new()
    ages.insert("Ada", 36)
    ages.insert("Alan", 41)

    if ages.get("Ada") is .some(age) {
        println(f"Ada is {age}")
    }
    known := ages.contains("Grace")
    println(f"{known}")
}
```

```output
Ada is 36
false
```
