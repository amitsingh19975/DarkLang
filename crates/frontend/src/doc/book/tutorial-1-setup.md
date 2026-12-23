# 1. Set up the project

In this tutorial you build a small to-do list, one step at a time. Each step is a complete program you can run.

## Create it

```bash
dark new todo
```

```bash
cd todo
```

## Run it

Replace `src/main.dk` with this program:

```dark
use std.io.{ println }

main :: fn() {
    println("my to-do list")
}
```

```output
my to-do list
```

```bash
dark run
```
