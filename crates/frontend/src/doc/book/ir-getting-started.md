# Getting started with DIL

DIL is the intermediate representation the Dark compiler works on. Its syntax and data model are MLIR's: a program
is a list of **operations**, each with operands, results and attributes, and some with **regions** of code inside
them. Operations are grouped in **dialects**: `arith` for arithmetic, `cf` for branches, `memref` for memory, and
so on. You can write DIL by hand, check it, optimize it and run it.

## A first program

```dil
func.func @add(%a: i32, %b: i32) -> i32 {
  %r = arith.addi %a, %b : i32
  func.return %r : i32
}

func.func @main() -> i32 {
  %x = arith.constant 2 : i32
  %y = arith.constant 40 : i32
  %s = func.call @add(%x, %y) : (i32, i32) -> i32
  func.return %s : i32
}
```

```output
42
```

Save it as `add.dil` and run its `main`:

```bash
dark dil --run main add.dil
```

## Reading a line

In `%r = arith.addi %a, %b : i32`:

- `%r` is the **result**. A `%name` is a value, and it is assigned exactly once.
- `arith.addi` is the operation: dialect `arith`, operation `addi`.
- `%a, %b` are the **operands**.
- `: i32` is the type.

A `@name` is a **symbol**, such as a function. It can be used before it is defined.

## The tool

`dark dil` takes a `.dil` file:

- `--check` runs the standard checks and reports what is wrong.
- `--dump-ir` prints the program as the compiler holds it.
- `--pipeline 'simplify, gvn'` runs the passes you name.
- `--run name` runs a function, and `--arg` gives it an argument.

A `.dk` program works too: `dark dil --dump-ir app.dk` shows the DIL the front end makes of it.

## When something is wrong

Errors point at the operation and say what to change.

```dil error(E057)
func.func @f(%a: i32) -> i64 {
  func.return %a : i32
}
```
