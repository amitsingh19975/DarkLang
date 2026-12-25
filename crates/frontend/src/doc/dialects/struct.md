```dil setup
func.func @example(%x: f32, %y: f32, %p: struct<x: f32, y: f32>)
```

## struct.make
Builds a struct from one value per field, in order.

```dil
%q = struct.make %x, %y : struct<x: f32, y: f32>
```

## struct.extract
Reads a field.

```dil
%a = struct.extract %p, x : struct<x: f32, y: f32>
```

## struct.insert
A copy of the struct with one field replaced.

```dil
%q = struct.insert %x into %p, y : struct<x: f32, y: f32>
```
