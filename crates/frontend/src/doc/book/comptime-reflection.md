# Type information

## Looking at a type

`T.Info` describes a type: its size, its kind, and for a struct its members.

```dark
use std.io.{ println }

Header :: struct { id: u32, length: u32 }

main :: fn() {
    println(f"{Header.Info.size} bytes")
}
```

```output
8 bytes
```

## Walking the fields

`T.Info.record()` gives the record of a struct, or `none` for another kind of type. With `#for` and `#insert` a function can work for any struct.

```dark
use std.io.{ println }

Point :: struct { x: i64, y: i64 }

show :: fn($T: type, value: in T) {
    record :: T.Info.record() ?? { return }
    #for member in record.members {
        println(f"{member.name} = {value.#insert(member.ident())}")
    }
}

main :: fn() {
    show(Point, Point.{ x = 1, y = 2 })
}
```

```output
x = 1
y = 2
```

`member.ident()` is the field's name as code, and `member.ty()` is its type.
