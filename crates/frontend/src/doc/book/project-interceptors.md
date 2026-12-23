# Compiler messages

While it compiles, the compiler sends messages to the build program. `build.dk` can listen, and answer by changing the program: add code, replace a declaration or remove it. This is how code generators, instrumentation and project rules are written, without a separate tool.

## An interceptor

An interceptor is a plugin: any struct with the methods of `b.Plugin` it cares about. This `build.dk` prints every declaration and changes three of them:

```dark ignore
b :: use std.build
use std.io.{ println }

Inspector :: struct {}
extend Inspector: b.Plugin {
    events :: fn(in self) -> []b.EventKind = [.declared]      // what to be told about
    mutatesAst :: fn(in self) -> bool = true                  // it changes the program
    onEvent :: fn(in self, job: b.Job, ev: b.Event) -> b.Change {
        match ev {
            .declared((kind, name)) => {
                println(f"declared {name}")
                if name == "main" { return .add("buildNote :: fn() -> str = \"added by build.dk\"") }
                if name == "greeting" { return .replace("greeting :: fn() -> str = \"replaced\"") }
                if name == "unused" { return .remove }
                return .keep
            },
            _ => return .keep,
        }
    }
}

build :: fn(w: inout b.Workspace) {
    b.defaultPackages(&w)
    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
    w.plugin(Inspector.{})
}
```

The program it builds:

```dark ignore
use std.io.{ println }

greeting :: fn() -> str = "hello"

unused :: fn() -> i64 = 1

main :: fn() {
    println(greeting())
    println(buildNote())        // not written here: build.dk adds it
}
```

`dark run` prints the declarations as they are reached, then the program's output:

```text
declared println
declared greeting
declared unused
declared main
replaced
added by build.dk
```

The compiler waits on each declaration until the interceptor answers.

## Answers

| `b.Change` | Effect |
|---|---|
| `.keep` | leave the declaration as it is |
| `.add(source)` | add this Dark source to the module |
| `.replace(source)` | compile this source in place of the declaration |
| `.remove` | drop the declaration |

`kind` is a `b.DeclKind`: `.function`, `.structDecl`, `.enumDecl`, `.unionDecl`, `.traitDecl`, `.constant` or `.other`.

## The parts of a plugin

| Method | Default | Purpose |
|---|---|---|
| `events` | none | the events to subscribe to |
| `onEvent` | `.keep` | answer one |
| `mutatesAst` | `false` | say that answers change the program |
| `setup` | nothing | configure the workspace when registered |
| `command`, `about`, `run` | none | add a `dark` subcommand |

Plugins that only read are told first. **A plugin's answer is used only when its `mutatesAst` is `true`.** (A closure given to `onEvent` is always heard.) A plugin may keep settings in its fields and is registered with `w.plugin(Name.{ ... })`.

## Without a type

For a small hook, give `onEvent` a closure:

```dark ignore
build :: fn(w: inout b.Workspace) {
    b.defaultPackages(&w)
    w.plugin(b.plugin.build)
    w.onEvent([.declared], { |job, ev| .keep }, mutatesAst = false)
}
```

## What is delivered today

Declarations are the one message an interceptor can answer. `b.EventKind` also names package, header, checked, lowered, missing and diagnostic events, but they are not delivered to plugins yet. Test events and progress drive the built-in build and test output.

An added or replaced declaration is ordinary source: it is checked like the rest, and it can be refused.

For work that only concerns one file or type, a function that returns `Code` is simpler, see [code as a value](comptime-code.html).
