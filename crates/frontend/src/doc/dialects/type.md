```dil setup
func.func @example()
```

## type.def
Defines a named type, with parameters.

```dil
type.def @pair = tuple<!gen.t<0>, !gen.t<0>>
```

## type.trait
Names a set of types: the union of others.

```dil
type.trait @numeric = integer, float
```
