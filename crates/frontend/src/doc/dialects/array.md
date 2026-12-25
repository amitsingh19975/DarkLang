```dil setup
func.func @example(%x: i32, %y: i32, %a: array<2xi32>)
```

## array.make
Builds an array from its elements.

```dil
%b = array.make %x, %y : array<2xi32>
```

## array.extract
Reads the element at a constant position.

```dil
%e = array.extract %a, 1 : array<2xi32>
```

## array.insert
A copy of the array with one element replaced.

```dil
%b = array.insert %x into %a, 0 : array<2xi32>
```
