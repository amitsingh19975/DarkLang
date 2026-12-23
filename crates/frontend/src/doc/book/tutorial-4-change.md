# 4. Change the list

Now wrap the list in a type with methods. Methods that change it take `inout self`.

```dark
use std.io.{ println }

State :: enum { open, done }

Task :: struct {
    title: str,
    state: State = .open,
}

Todo :: struct { tasks: Vec(Task) }

extend Todo {
    new :: fn() -> Todo = Todo.{ tasks = Vec(Task).new() }

    add :: fn(inout self, title: str) {
        self.tasks.push(Task.{ title })
    }

    finish :: fn(inout self, title: str) {
        for inout task in self.tasks {
            if task.title == title {
                task.state = .done
            }
        }
    }

    openCount :: fn(self) -> usize {
        count := 0usize
        for task in self.tasks {
            if task.state is .open { count += 1 }
        }
        return count
    }
}

main :: fn() {
    todo := Todo.new()
    todo.add("learn Dark")
    todo.add("write a program")
    todo.finish("learn Dark")
    println(f"{todo.openCount()} task left")
}
```

```output
1 task left
```
