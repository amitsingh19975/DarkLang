# Traits

A trait describes what a type can do. A generic function uses a trait in `where` or `some` to say what it needs.

## Declaring and conforming

`Name :: trait { ... }` lists the required functions. `extend Type: Name` supplies them and the compiler checks that nothing is missing.

```dark
use std.io.{ println }

Area :: trait {
    area :: fn(self) -> f64
}

Square :: struct { side: f64 }

extend Square: Area {
    area :: fn(self) -> f64 = self.side * self.side
}

report :: fn(shape: some Area) { println(f"{shape.area()}") }

main :: fn() {
    report(Square.{ side = 3.0 })
}
```

```output
9
```

`report(shape: $T) where Area(T)` means the same, with a name for the type.

## Conformance is structural

A type satisfies a trait when it has the members with the required signatures. `extend T: Trait` checks and documents that, and is not needed unless the trait is marked `@explicit`.

```dark
use std.io.{ println }

Speaks :: trait { speak :: fn(self) -> str }

Dog :: struct {}
extend Dog { speak :: fn(self) -> str = "woof" }

hear :: fn(a: some Speaks) { println(a.speak()) }

main :: fn() { hear(Dog.{}) }
```

```output
woof
```

## Associated types

A bodiless `Name: type` is a type each conforming type chooses. It is read as `Self.Name`, or `T.Name` outside.

```dark
use std.io.{ println }

Source :: trait {
    Item: type
    get :: fn(self) -> Self.Item
}

Seven :: struct {}
extend Seven: Source { get :: fn(self) -> i64 = 7 }

read :: fn(s: some Source) -> s.Type.Item = s.get()

main :: fn() { println(f"{read(Seven.{})}") }
```

```output
7
```

## Refining a trait

The traits after `:` are required too.

```dark
use std.io.{ println }

Named :: trait { name :: fn(self) -> str }
Greeter :: trait: Named { greet :: fn(self) -> str }

Bot :: struct {}
extend Bot: Greeter {
    name :: fn(self) -> str = "bot"
    greet :: fn(self) -> str = "beep"
}

both :: fn(x: some Greeter) { println(f"{x.name()}: {x.greet()}") }

main :: fn() { both(Bot.{}) }
```

```output
bot: beep
```

## Shared behaviour

A member with a body written inside a trait is not inherited yet. Give every conforming type a shared function with an extension over the trait.

```dark
use std.io.{ println }

Area :: trait { area :: fn(self) -> i64 }

extend $T where Area(T) {
    doubled :: fn(self) -> i64 = self.area() * 2
}

Square :: struct { side: i64 }
extend Square: Area { area :: fn(self) -> i64 = self.side * self.side }

main :: fn() { println(f"{Square.{ side = 3 }.doubled()}") }
```

```output
18
```

## Traits as functions: fn.trait

`trait { ... }` is shorthand. A trait is a function of the flavour `fn.trait`, run while compiling. Its first parameter, `Requires($T)`, records what the type `T` must have.

| Call | Requires |
|---|---|
| `r.method("name", fn() -> R)` | a method (the receiver is left out) |
| `r.field("name", T)` | a field |
| `r.op(==, fn(T) -> bool)` | an operator |
| `r.extends(Other)` | everything another trait requires |
| `r.require(condition, "why")` | a compile-time condition, with its message |

```dark
use std.io.{ println }
use std.core.trait.{ Requires }

Barks :: fn.trait(r: Requires($T)) {
    r.method("bark", fn() -> str)
}

Dog :: struct {}
extend Dog { bark :: fn(self) -> str = "woof" }

play :: fn(x: $T) where Barks(T) { println(x.bark()) }

main :: fn() { play(Dog.{}) }
```

```output
woof
```

Because it is a function, it can test anything known about the type, and it can take more parameters, which a use writes after the type.

```dark
use std.io.{ println }
use std.core.trait.{ Requires }

FitsIn :: fn.trait(r: Requires($T), $N: usize) {
    r.require(T.Info.size <= N, "the type is too large")
}

store :: fn(x: $T) -> T where FitsIn(T, 8) { return x }

main :: fn() { println(f"{store(5i64)}") }
```

```output
5
```

A predicate that only answers yes or no may be written as a `bool` function.

```dark
use std.io.{ println }

Small :: fn.trait(T: type) -> bool = T.Info.size < 4

pack :: fn(x: $T) -> T where Small(T) { return x }

main :: fn() { println(f"{pack(3u8)}") }
```

```output
3
```

## Traits from the standard library

`Copy`, `Move`, `Send`, `Sync`, `Sized`, `Pod` and `NeedsDrop` describe what a value can do. `Eq`, `Hash`, `PartialOrd`, `Integer` and `Numeric` describe its operations. `Display` and `Debug` control printing, see [Text](book-text.html).

## Returning some Trait

`some Trait` as a result hides the type while still being one fixed type, with no run-time cost.

```dark
use std.io.{ println }

Area :: trait { area :: fn(self) -> i64 }

Unit :: struct {}
extend Unit: Area { area :: fn(self) -> i64 = 1 }

make :: fn() -> some Area = Unit.{}

main :: fn() { println(f"{make().area()}") }
```

```output
1
```

## Dynamic dispatch

`Dyn(Trait)` holds any type that satisfies the trait, chosen at run time, and calls go through a table.

```dark
use std.io.{ println }
use std.core.dyn.{ Dyn }

Shape :: trait { area :: fn(self) -> i64 }

Square :: struct { side: i64 }
extend Square: Shape { area :: fn(self) -> i64 = self.side * self.side }

Line :: struct { length: i64 }
extend Line: Shape { area :: fn(self) -> i64 = 0 }

show :: fn(s: Dyn(Shape)) { println(f"{s.area()}") }

main :: fn() {
    show(Square.{ side = 3 })
    show(Line.{ length = 4 })
}
```

```output
9
0
```
