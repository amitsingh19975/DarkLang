```dil setup
func.func @example(%a: index, %b: index)
```

## index.add
Addition.

```dil
%r = index.add %a, %b
```

## index.sub
Subtraction.

```dil
%r = index.sub %a, %b
```

## index.mul
Multiplication.

```dil
%r = index.mul %a, %b
```

## index.divs
Signed division.

```dil
%r = index.divs %a, %b
```

## index.divu
Unsigned division.

```dil
%r = index.divu %a, %b
```

## index.rems
Signed remainder.

```dil
%r = index.rems %a, %b
```

## index.remu
Unsigned remainder.

```dil
%r = index.remu %a, %b
```

## index.ceildivs
Signed division rounding up.

```dil
%r = index.ceildivs %a, %b
```

## index.ceildivu
Unsigned division rounding up.

```dil
%r = index.ceildivu %a, %b
```

## index.floordivs
Signed division rounding down.

```dil
%r = index.floordivs %a, %b
```

## index.maxs
Signed maximum.

```dil
%r = index.maxs %a, %b
```

## index.maxu
Unsigned maximum.

```dil
%r = index.maxu %a, %b
```

## index.mins
Signed minimum.

```dil
%r = index.mins %a, %b
```

## index.minu
Unsigned minimum.

```dil
%r = index.minu %a, %b
```

## index.and
Bitwise and.

```dil
%r = index.and %a, %b
```

## index.or
Bitwise or.

```dil
%r = index.or %a, %b
```

## index.xor
Bitwise exclusive or.

```dil
%r = index.xor %a, %b
```

## index.shl
Shift left.

```dil
%r = index.shl %a, %b
```

## index.shrs
Shift right keeping the sign.

```dil
%r = index.shrs %a, %b
```

## index.shru
Shift right filling with zeros.

```dil
%r = index.shru %a, %b
```

## index.cmp
Compares two indices.

```dil
%r = index.cmp slt(%a, %b)
```

## index.constant
An `index` constant.

```dil
%r = index.constant 8
```

## index.bool.constant
A boolean constant.

```dil
%r = index.bool.constant true
```

## index.casts
Signed conversion between `index` and an integer.

```dil
%r = index.casts %a : index to i64
```

## index.castu
Unsigned conversion between `index` and an integer.

```dil
%r = index.castu %a : index to i64
```

## index.floordivu
Unsigned division rounding down.

```dil
%r = index.floordivu %a, %b
```

## index.sizeof
The width of `index` in bits.

```dil
%r = index.sizeof
```
