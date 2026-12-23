# 3. Keep a list

Put tasks in a `Vec` and print them with a loop. `match` turns each state into a mark.

```dark
use std.io.{ println }

State :: enum { open, done }

Task :: struct {
    title: str,
    state: State = .open,
}

mark :: fn(state: State) -> str {
    return match state {
        .open => "[ ]",
        .done => "[x]",
    }
}

show :: fn(tasks: Vec(Task)) {
    for task in tasks {
        println(f"{mark(task.state)} {task.title}")
    }
}

main :: fn() {
    tasks := Vec(Task).new()
    tasks.push(Task.{ title = "learn Dark" })
    tasks.push(Task.{ title = "write a program", state = .done })
    show(tasks)
}
```

```output
[ ] learn Dark
[x] write a program
```

`show` only reads the list, so it needs no mode: `in` is the default.
