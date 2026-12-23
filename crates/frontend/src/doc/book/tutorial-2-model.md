# 2. Model a task

A task has a title and a state. The state is one of a fixed set, so use an enum, and group both in a struct.

```dark
use std.io.{ println }

State :: enum { open, done }

Task :: struct {
    title: str,
    state: State = .open,
}

main :: fn() {
    task := Task.{ title = "learn Dark" }
    println(f"{task=}")
}
```

```output
task = Task { title: "learn Dark", state: open }
```

`state` has a default, so a new task only needs a title. `{task=}` prints the whole value.
