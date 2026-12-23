# The context and allocators

Every `fn` is handed a hidden value, `context`, holding the things a caller may want to replace for a whole call tree: the allocator, a temporary allocator, the logger and the panic handler. Library containers allocate from `context.allocator`.

## Changing it

Assigning to `context` or one of its fields changes it for the rest of the current block and for what that block calls. The caller never sees it, and nothing has to be restored.

```dark
use std.io.{ println }
use std.arena.{ Arena }
use std.core.dyn.{ Dyn }
use std.allocator.{ Allocator }

build :: fn() -> usize {
    v: Vec(i64) = [1, 2, 3]
    return v.len()
}

main :: fn() {
    arena := Arena.new()
    {
        context.allocator = arena.asDyn(Allocator)
        println(f"{build()}")
    }
}
```

```output
3
```

## Scratch memory

`tempScope` runs a block against a region of the temporary allocator and gives all of it back when the block returns.

```dark
use std.io.{ println }
use std.context.{ tempScope }

main :: fn() {
    total := tempScope(move {
        v: Vec(i64) = [1, 2, 3]
        v[0] + v[2]
    })
    println(f"{total}")
}
```

```output
4
```

## Without a context

C functions, and functions marked `@contextless`, receive none. They cannot call anything that reads it, so no printing and no containers. See [Attributes](book-attributes.html).
