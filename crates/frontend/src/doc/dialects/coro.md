```dil setup
func.func @example(%v: i64)
```

## coro.yield
Suspends a generator and hands a value to its caller.

```dil
coro.yield %v : i64
```

## coro.suspend
Suspends an async coroutine, handing control to the scheduler.

```dil
coro.suspend
```
