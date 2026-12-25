```dil setup
func.func @example(%c: i1, %x: i32, %flag: i32, %i: index, %n: index)
```

## cf.br
Jumps to another block, passing values as that block's arguments.

```dil
  cf.br ^next(%x : i32)
^next(%y: i32):
```

## cf.cond_br
Jumps to the first block when the condition is true and to the second when it is false.

```dil
  cf.cond_br %c, ^yes, ^no
^yes:
  cf.br ^no
^no:
```

## cf.switch
Jumps to the block of the case that equals the integer, or to the default block.

```dil
  cf.switch %flag : i32, [default: ^other, 0: ^zero]
^zero:
  cf.br ^other
^other:
```

## cf.assert
Stops the program with the message when the condition is false.

```dil
cf.assert %c, "the condition does not hold"
```

## cf.panic
Stops the program with the message. Nothing after it runs.

```dil
func.func @fail() {
  cf.panic "not supported"
}
```
