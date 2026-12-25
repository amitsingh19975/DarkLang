```dil setup
func.func @example(%a: i64, %b: i64)
```

## asm.block
Inline assembly. Registers on the way in and out, and those destroyed, are written on the operation.

```dil
%r = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) {
  adds x0, x0, x1
}
```
