```dil setup
func.func @example()
```

## target.if
Keeps its body only when the target matches; `else if` and `else` are optional.

```dil
target.if {arch = "aarch64"} {
} else {
}
```

## target.yield
Ends the body of a `target.if`. It is added for you and passes no values.

```dil
target.if {os = "linux"} {
  target.yield
}
```
