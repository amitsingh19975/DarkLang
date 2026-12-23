# Async

Async code in Dark has no colour: there is no `async fn` and no `await` on ordinary calls. A function written normally suspends when it waits, if it runs under `async.run`, and blocks the thread if it does not.

## Running tasks

```dark
use std.io.{ println }
async :: use std.async

work :: fn(n: i64) -> i64 = n * 2

main :: fn() {
    result := async.run(move { work(21) })
    println(f"{result}")
}
```

```output
42
```

## Scopes and tasks

A scope waits for everything started in it. `launch` starts a task with no result, `async` starts one whose `await` gives its result.

```dark
use std.io.{ println }
async :: use std.async

main :: fn() {
    total := async.run(move {
        async.scope(fn(inout s) -> i64 {
            s.launch(move { println("in a task") })
            task := s.async(move { 20i64 })
            return task.await() + 1
        })
    })
    println(f"{total}")
}
```

```output
in a task
21
```

## Sleeping, yielding, timeouts

```dark
use std.io.{ println }
async :: use std.async
use std.time.{ Duration }

main :: fn() {
    async.run(move {
        async.detach(move { println("detached") })
        async.yieldNow()
        async.sleep(Duration.fromMillis(1))
        r := async.timeout(Duration.fromMillis(100), move { 5i64 })
        println(f"{r ?? 0}")
    })
}
```

```output
detached
5
```

## Blocking work and several workers

`spawnBlocking` moves work that would stall the runtime to another thread. `runMulti` runs a pool of workers, and `runShards` one executor per core.

```dark
use std.io.{ println }
async :: use std.async

main :: fn() {
    a := async.run(move { async.spawnBlocking(move { 6i64 }) })
    b := async.runMulti(2, move { |pool| 7i64 })
    println(f"{a} {b}")
}
```

```output
6 7
```

## Generators

A function returning `Coroutine(Y)` pauses at each `yield` and can be looped over. It needs no runtime and no heap.

```dark
use std.io.{ println }
use std.coro.{ Coroutine }

countUp :: fn(limit: i64) -> Coroutine(i64) {
    i: i64 = 0
    while i < limit {
        yield i
        i += 1
    }
}

main :: fn() {
    for x in countUp(3) { println(f"{x}") }
}
```

```output
0
1
2
```
