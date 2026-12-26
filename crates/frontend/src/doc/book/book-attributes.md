# Attributes

An attribute, `@name` before a declaration, states a property, a layout or a hint. It does not change how the body is written.

## Calling and the context

Every `fn` receives a hidden `context` argument that carries the allocator, the logger and the panic handler. `@contextless` removes it. Signal handlers, C callbacks and allocators use this. Such a function cannot call anything that needs the context.

```dark
use std.io.{ println }

@contextless
square :: fn(x: i64) -> i64 = x * x

run :: fn(f: @contextless fn(i64) -> i64) -> i64 = f(3)

main :: fn() {
    println(f"{run(square)}")
}
```

```output
9
```

```dark error
use std.io.{ println }

@contextless
hello :: fn() { println("hi") }

main :: fn() {
    hello()
}
```

```output
error[E357]: `println` needs the context, and there is none here: assign
             context first
   ├─[main.dk:4:17]
   │
 4 | hello :: fn() { println("hi") }
   ┆                 ^^^^^^^^^^^^^
   │
error: the context is used where there is none
```

## Optimisation hints

| Attribute | Meaning |
|---|---|
| `@inline`, `@inline(always)`, `@inline(never)` | whether to inline |
| `@hot`, `@cold` | how often it runs |
| `@tailcall(must)` | on a `return`: the call must reuse the frame |
| `@cost(work = .linear)` | how its work grows, for rewrites |

```dark
use std.io.{ println }

@inline(always)
square :: fn(x: i64) -> i64 = x * x

count :: fn(n: i64, total: i64) -> i64 {
    if n == 0 { return total }
    return @tailcall(must) count(n - 1, total + 1)
}

main :: fn() {
    println(f"{square(5)} {count(100000, 0)}")
}
```

```output
25 100000
```

## Promises

| Attribute | Promise |
|---|---|
| `@pure` | no effects |
| `@noexit` | never ends the process (no `exit` or `abort`) |
| `@unsafe` | the caller must write `unsafe { }` |

```dark error
use std.io.{ println }

@pure
log :: fn() { println("x") }

main :: fn() { log() }
```

```output
error[E174]: the pure function @log does something with an effect: func.call
             @println
   ├─[main.dk:4:15]
   │
 4 | log :: fn() { println("x") }
   ┆               ^^^^^^^^^^^^
   │
   │
   │ ╭─ Help ───────────────────────────────────────────────────────────────╮
   │ │ a pure function writes nothing but its own local buffers, calls only │
   ╰─┤ pure functions and has no other effect                               │
     │ it may read what it is given, but not change it                      │
     ╰──────────────────────────────────────────────────────────────────────╯
```

```dark error
@unsafe
poke :: fn() {}

main :: fn() { poke() }
```

```output
error[E294]: calling an `@unsafe` function needs an unsafe block
   ├─[main.dk:4:16]
   │
 4 | main :: fn() { poke() }
   ┆                ▲╍╍╍╍╍
   ┆                │
   │                │╭─ Found ────────────────────────────────────────────────╮
   │                ╰┤ calling an `@unsafe` function requires an unsafe block │
   │                 ╰────────────────────────────────────────────────────────╯
   │
 4 ┃− main :: fn() { poke() }
 4 ┃+ main :: fn() { unsafe { poke() } }
   │
   │ ╭─ Suggested ─────────────╮
   ├─┤ wrap it in `unsafe { }` │
   │ ╰─────────────────────────╯
   │
   │ ╭─ Help ────────────────────────────────────────────────────────────────╮
   ╰─┤ `poke` is marked `@unsafe`; verify its safety contract before calling │
     │ it, or mark the enclosing function `@unsafe`                          │
     ╰───────────────────────────────────────────────────────────────────────╯
```

`@noexit` matters for foreign code. While running code in the VM, such as a documentation test, a call into an external library normally goes to a child process, so that a crash or an `exit` cannot take the tool down with it. Marking the declaration `@noexit` or `@pure` says that it is safe to run in the tool's own process. The compiler takes your word for it. `@pure` and `@unsafe` are checked, as below. A function that does not come back to its caller has the result type `never`.

## Visibility

`@private` limits a declaration to its package, `@private(file)` to its file. `@deprecated("...")` and `@since(N)` record the history of an API.

```dark
use std.io.{ println }

@private(file)
secret :: fn() -> i64 = 7

@deprecated("use secret")
old :: fn() -> i64 = secret()

main :: fn() { println(f"{secret()}") }
```

```output
7
```

## Layout

| Attribute | Layout |
|---|---|
| none or `@repr(c)` | declaration order, as C lays it out |
| `@repr(reorder)` | fields reordered to cut padding |
| `@repr(packed)` | one integer holding the fields' bits |
| `@repr(transparent)` | the same as its single field |
| `@align(N)` | at least this alignment |

```dark
use std.io.{ println }

Plain :: struct { a: u8, b: i64, c: u8 }
@repr(reorder)
Tight :: struct { a: u8, b: i64, c: u8 }
@repr(packed)
Nibbles :: struct { low: u4, high: u4 }

main :: fn() {
    println(f"{Plain.Info.size} {Tight.Info.size} {Nibbles.Info.size}")
}
```

```output
24 16 1
```

## Globals

`@thread_local` gives each thread its own copy of a global.

```dark
use std.io.{ println }

@thread_local
hits: i64 = 1

main :: fn() { println(f"{hits}") }
```

```output
1
```

## Contracts

`pre` and `post` are clauses, not attributes. `@invariant(cond)` on a struct is checked when a value is made or changed.

```dark panic
@invariant(self.level >= 0)
Tank :: struct { level: i64 }

main :: fn() {
    x: i64 = -1
    t := Tank.{ level = x }
}
```

```output
panic: struct invariant violated: self.level >= 0
   ├─[main.dk:6:10]
   │
 6 |     t := Tank.{ level = x }
   ┆          ^^^^^^^^^^^^^^^^^^
   │
```

## Destructors

`@drop` marks the method run when a value dies. `@drop(.explicit, "why")` makes forgetting to call it an error.

```dark
use std.io.{ println }

Log :: struct { id: i64 }
extend Log { @drop close :: fn(move self) { println(f"close {self.id}") } }

main :: fn() {
    a := Log.{ id = 1 }
    println("working")
}
```

```output
close 1
working
```

```dark error
Ticket :: struct { n: i64 }
extend Ticket { @drop(.explicit, "redeem the ticket") redeem :: fn(move self) {} }

main :: fn() {
    t := Ticket.{ n = 1 }
}
```

```output
error[E338]: linear value t of type Ticket goes out of scope without being
             explicitly consumed
   ├─[main.dk:5:1]
   │
 5 | t := Ticket.{ n = 1 }
   ┆ ▲╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍╍
   ┆ │
   │ │╭─ Found ────────────────────────╮
   │ ╰┤ t goes out of scope unconsumed │
   │  ╰────────────────────────────────╯
   │
   │
   │ ╭─ Help ───────────────────────────────────────╮
   ╰─┤ consume t with .redeem() — redeem the ticket │
     ╰──────────────────────────────────────────────╯
```

## Calling C

`@import` declares a function implemented outside Dark, and `@export` makes a Dark function visible to C. Either one can stand before `{ }` to apply to every function inside, and `.c` is short for `cc = .c`. See [FFI](book-ffi.html).

```dark
use std.io.{ println }

@import(name = "labs")
cAbs :: fn(x: i64) -> i64

main :: fn() {
    println(f"{unsafe { cAbs(-3) }}")
}
```

```output
3
```

## Attributes the library uses

These appear in the standard library. Ordinary programs rarely need them.

| Attribute | Purpose |
|---|---|
| `@compiler(X)` | binds a declaration to something the compiler knows |
| `@borrows(a)` | which parameter a returned view borrows from |
| `@loans(end)` | a call that ends outstanding borrows |
| `@resource(...)` | tracks a handle that must be released |
| `@contract(...)`, `@fact` | facts the checker or rewriter may use |
| `@semantics(...)` | marks a function for diagnostics |
| `@autoreleasepool` | Objective-C memory pools |
| `@doc(hidden)` | leaves a declaration out of the reference |
| `@shadow` | lets a syntax form replace an earlier one |
| `@explicit` | a trait that must be conformed to in words |
| `@caller` | a parameter the compiler fills from the calling function |
