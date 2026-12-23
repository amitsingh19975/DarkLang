# 6. Add tests

Tests live next to the code. This one checks that a task can be finished.

```dark
use std.testing.{ test, assert }

State :: enum { open, done }

Task :: struct {
    title: str,
    state: State = .open,
}

finish :: fn(task: inout Task) {
    task.state = .done
}

#[test]
finishingMarksATaskDone :: fn() {
    task := Task.{ title = "learn Dark" }
    finish(&task)
    assert(task.state is .done)
}
```

```bash
dark test
```

You have built a program with structs, enums, collections, methods, errors and tests. Continue with the guide, or browse the standard library.
