```dil setup
func.func @example()
```

## ub.poison
A value nothing says anything about, as a read of memory never written gives.

```dil
%p = ub.poison : i32
```
