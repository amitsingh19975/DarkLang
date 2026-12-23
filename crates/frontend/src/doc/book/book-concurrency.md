# Threads and synchronisation

Threads run code at the same time. The compiler refuses, while compiling, to share anything that is not safe to share. For tasks that wait more than they compute, see [Async](book-async.html).

## Starting a thread

`thread.spawn` runs a closure on a new thread and returns a handle. `join` waits for the thread and gives its result.

```dark
use std.io.{ println }
thread :: use std.thread

main :: fn() {
    base: i64 = 100
    a := thread.spawn(move { base + 1i64 })
    b := thread.spawn(move { base + 2i64 })
    println(f"{a.join() + b.join()}")
}
```

```output
203
```

## What may cross threads

The closure must be `Send`: it has to own what it captures, or capture only things that are safe to use from several threads. Changing a plain local from a thread is refused.

```dark error
thread :: use std.thread

main :: fn() {
    n: i64 = 0
    h := thread.spawn(fn() { n += 1 })
}
```

```output
error[E330]: closure mutably borrows `n` and cannot satisfy `Send`
   ├─[main.dk:5:19]
   │
 5 | h := thread.spawn(fn() { n += 1 })
   ┆                   ╍╍     ~
   ┆                   1      2
   │
   ├─1  closure cannot escape this scope
   │
   ├─2  `n` is mutably borrowed here
   │
   │ ╭─ Help ───────────────────────────────────────────────────────────────╮
   ╰─┤ use `move { ... }` to transfer ownership, or a scoped `Sync` closure │
     ╰──────────────────────────────────────────────────────────────────────╯
```

`Rc` counts without atomics, so it cannot cross threads. Use `Arc`.

```dark error
thread :: use std.thread
use std.sync.rc.{ Rc }

main :: fn() {
    r := Rc.new(1i64)
    h := thread.spawn(move { r.strongCount() })
}
```

```output
error[E330]: closure captures non-`Send` variable `r` of type `Rc(i64)`
   ├─[main.dk:6:19]
   │
 6 | h := thread.spawn(move { r.strongCount() })
   ┆                   ╍╍╍╍   ~
   ┆                   1      2
   │
   ├─1  closure cannot escape this scope
   │
   ├─2  `r` is captured here
   │
   │ ╭─ Help ────────────────────────────────────────────────────────────╮
   ╰─┤ use a thread-safe type such as `Arc` / `Mutex`, or keep it on the │
     │ current thread                                                    │
     ╰───────────────────────────────────────────────────────────────────╯
```

## Arc and Mutex

`Arc(T)` is shared ownership across threads: `clone` makes another owner. `Mutex(T)` lets one thread at a time reach the value. `lock` returns a guard, and the lock is released when the guard dies.

```dark
use std.io.{ println }
use std.sync.arc.{ Arc }
use std.sync.mutex.{ Mutex }
thread :: use std.thread

main :: fn() {
    count := Arc.new(Mutex.new(0i64))
    other := count.clone()
    h := thread.spawn(move {
        guard := other.lock()
        guard.* += 1
    })
    h.join()
    guard := count.lock()
    println(f"{guard.*}")
}
```

```output
1
```

`with` locks only for the length of one closure.

```dark
use std.io.{ println }
use std.sync.mutex.{ Mutex }

main :: fn() {
    m := Mutex.new(1i64)
    m.with { |inout v| v += 1 }
    guard := m.lock()
    println(f"{guard.*}")
}
```

```output
2
```

## Readers and writers

`RwLock(T)` allows many readers or one writer.

```dark
use std.io.{ println }
use std.sync.rwlock.{ RwLock }

main :: fn() {
    value := RwLock.new(1i64)
    {
        w := value.write()
        w.* += 4
    }
    r := value.read()
    println(f"{r.*}")
}
```

```output
5
```

## Channels

`bounded(T, capacity)` makes a sender and a receiver. `send` waits while the channel is full and `recv` waits while it is empty.

```dark
use std.io.{ println }
use std.sync.channel.{ bounded }
thread :: use std.thread

main :: fn() {
    ch := bounded(i64, 4)
    tx := ch.tx.clone()
    h := thread.spawn(move {
        _ = tx.send(5)
    })
    h.join()
    println(f"{ch.rx.recv() ?? 0}")
}
```

```output
5
```

## Atomics

```dark
use std.io.{ println }
use std.core.atomic.{ Atomic }

main :: fn() {
    hits := Atomic(i64).new(1)
    _ = hits.fetchAdd(2, .seqCst)
    println(f"{hits.load(.seqCst)}")
}
```

```output
3
```

## Once

`OnceLock(T)` holds a value that is initialised the first time it is asked for.

```dark
use std.io.{ println }
use std.sync.once.{ OnceLock }

main :: fn() {
    cache := OnceLock(i64).new()
    p := cache.getOrInit(move { 7 })
    unsafe { println(f"{p.*}") }
}
```

```output
7
```

## The rest of std.sync

| Type | Use |
|---|---|
| `Condvar` | wait until a condition holds |
| `Barrier`, `Latch` | wait until several threads arrive |
| `Semaphore` | limit how many may proceed |
| `SpscQueue`, `MpscQueue`, `MpmcQueue` | lock-free queues |
| `LockFreeStack`, `WorkStealDeque` | lock-free stack and work stealing |

`ThreadLocal(T)` and `@thread_local` give each thread its own value. `thread.scope` runs threads that are all joined before it returns, and `thread.availableParallelism()` says how many can run at once.
