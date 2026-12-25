# The two syntaxes

As in MLIR, every operation can be written in two ways: the **generic form**, which is the same for all of them,
and the **custom form** a dialect gives its operations to make them readable.

## Generic form

The core parses it, so it works for any operation of any dialect, with or without a custom form.

```text
%results = "dialect.op"(%operands)      the name is a string; operands are always in parentheses
             [^successor, ...]          blocks it may branch to   (optional)
             <{property = value}>       properties                (optional)
             ({ ... }, { ... })         regions of code           (optional)
             {attribute = value}        attributes                (optional)
             : (types) -> (types)       the operands' and results' types   (required)
             loc("file":line:column)    where it comes from       (optional)
```

The parts come in that order. A whole program in it:

```dil
"func.func"() <{sym_name = "add", function_type = (i32, i32) -> i32}> ({
^bb0(%a: i32, %b: i32):
  %r = "arith.addi"(%a, %b) : (i32, i32) -> i32
  "func.return"(%r) : (i32) -> ()
}) : () -> ()

"func.func"() <{sym_name = "main", function_type = () -> i32}> ({
  %x = "arith.constant"() <{value = 2 : i32}> : () -> i32
  %y = "arith.constant"() <{value = 40 : i32}> : () -> i32
  %s = "func.call"(%x, %y) <{callee = @add}> : (i32, i32) -> i32
  "func.return"(%s) : (i32) -> ()
}) : () -> ()
```

```output
42
```

## Custom form

A dialect parses its own operations, and each leaves out what it can work out. The same program:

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

The two are the same program to the compiler, which prints it in the custom form. The
[operations](ops.html) pages give each operation's own syntax; where one has none, it is written in the generic
form. The [reference](irref-operations.html) has the exact rules.
