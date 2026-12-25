```dil setup
!T = !gen.t<0: number>
!I = !gen.t<1: integer>
func.func @example(%a: !T, %b: !T, %m: !I, %n: !I)
```

## gen.add
Addition of the concrete type.

```dil
%r = gen.add %a, %b : !T
```

## gen.sub
Subtraction.

```dil
%r = gen.sub %a, %b : !T
```

## gen.mul
Multiplication.

```dil
%r = gen.mul %a, %b : !T
```

## gen.div
Division.

```dil
%r = gen.div %a, %b : !T
```

## gen.rem
Remainder.

```dil
%r = gen.rem %a, %b : !T
```

## gen.eq
Equal?

```dil
%r = gen.eq %a, %b : !T
```

## gen.ne
Not equal?

```dil
%r = gen.ne %a, %b : !T
```

## gen.lt
Less than?

```dil
%r = gen.lt %a, %b : !T
```

## gen.le
Less than or equal?

```dil
%r = gen.le %a, %b : !T
```

## gen.gt
Greater than?

```dil
%r = gen.gt %a, %b : !T
```

## gen.ge
Greater than or equal?

```dil
%r = gen.ge %a, %b : !T
```

## gen.neg
Negation.

```dil
%r = gen.neg %a : !T
```

## gen.zero
The zero of the type.

```dil
%r = gen.zero : !T
```

## gen.one
The one of the type.

```dil
%r = gen.one : !T
```

## gen.cast
Converts to another type.

```dil
%r = gen.cast %a : !T to f64
```

## gen.sizeof
The size of a type in bytes.

```dil
%r = gen.sizeof : !T
```

## gen.alignof
The alignment of a type in bytes.

```dil
%r = gen.alignof : !T
```

## gen.and
Bitwise and.

```dil
%r = gen.and %m, %n : !I
```

## gen.or
Bitwise or.

```dil
%r = gen.or %m, %n : !I
```

## gen.xor
Bitwise exclusive or.

```dil
%r = gen.xor %m, %n : !I
```

## gen.shl
Shift left.

```dil
%r = gen.shl %m, %n : !I
```

## gen.shr
Shift right.

```dil
%r = gen.shr %m, %n : !I
```

## gen.trait
Names a bound: the operations a type must support.

```dil
gen.trait @numeric = [add, sub, mul, eq, ord, zero, one]
```
