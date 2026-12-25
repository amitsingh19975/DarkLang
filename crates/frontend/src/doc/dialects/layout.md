```dil setup
func.func @example()
```

## layout.size_of
The size of a type, in bytes.

```dil
%n = layout.size_of : struct<a: i8, b: i32>
```

## layout.align_of
The alignment of a type, in bytes.

```dil
%m = layout.align_of : struct<a: i8, b: i32>
```

## layout.offset_of
Where a field of a struct starts, in bytes.

```dil
%o = layout.offset_of b : struct<a: i8, b: i32>
```

## layout.cache_line
The size of the target's cache line, in bytes.

```dil
%l = layout.cache_line
```

## layout.cache_pad
How far apart threads should keep their own data (one cache line, or two).

```dil
%p = layout.cache_pad
```

## layout.cache_size
The size of a level of the data cache, in bytes; 0 if there is none.

```dil
%c = layout.cache_size {level = 1}
```
