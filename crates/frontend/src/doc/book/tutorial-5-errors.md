# 5. Handle mistakes

Finishing a task that does not exist should be reported. Return a `Result` and let the caller decide.

```dark
use std.io.{ println }

State :: enum { open, done }

Task :: struct {
    title: str,
    state: State = .open,
}

TodoError :: enum { notFound }

finish :: fn(tasks: inout Vec(Task), title: str) -> () ! TodoError {
    for inout task in tasks {
        if task.title == title {
            task.state = .done
            return .ok(())
        }
    }
    return .err(.notFound)
}

main :: fn() {
    tasks := Vec(Task).new()
    tasks.push(Task.{ title = "learn Dark" })

    match finish(&tasks, "sleep") {
        .ok(_) => println("done"),
        .err(e) => println(f"error: {e=}"),
    }
}
```

```output
error: e = notFound
```
