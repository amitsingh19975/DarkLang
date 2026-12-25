```dil setup
func.func @example(%n: index)
```

## builtin.module
The container of a program: its functions and globals.

```dil
module @demo {
  func.func private @f()
}
```

## builtin.unrealized_conversion_cast
A placeholder that lets two dialects disagree about a value's type while one is converted to the other.

```dil
%r = builtin.unrealized_conversion_cast %n : index to i64
```
