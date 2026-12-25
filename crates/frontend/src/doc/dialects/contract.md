```dil setup
func.func @example(%ok: i1)
```

## contract.requires
A `pre` clause: what a caller must make true. Checked at run time until a verifier has proved it.

```dil
contract.requires %ok, "n must be positive"
```

## contract.ensures
A `post` clause: what the function promises when it returns.

```dil
contract.ensures %ok, "the result is sorted"
```
