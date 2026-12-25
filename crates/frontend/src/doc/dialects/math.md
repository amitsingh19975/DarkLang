```dil setup
func.func @example(%x: f64, %y: f64, %a: i32, %b: i32)
```

## math.absf
Absolute value.

```dil
%r = math.absf %x : f64
```

## math.sqrt
Square root.

```dil
%r = math.sqrt %x : f64
```

## math.rsqrt
One over the square root.

```dil
%r = math.rsqrt %x : f64
```

## math.cbrt
Cube root.

```dil
%r = math.cbrt %x : f64
```

## math.exp
e to the power of the value.

```dil
%r = math.exp %x : f64
```

## math.exp2
2 to the power of the value.

```dil
%r = math.exp2 %x : f64
```

## math.expm1
`exp(x) - 1`, accurate near zero.

```dil
%r = math.expm1 %x : f64
```

## math.log
Natural logarithm.

```dil
%r = math.log %x : f64
```

## math.log2
Logarithm to base 2.

```dil
%r = math.log2 %x : f64
```

## math.log10
Logarithm to base 10.

```dil
%r = math.log10 %x : f64
```

## math.log1p
`log(1 + x)`, accurate near zero.

```dil
%r = math.log1p %x : f64
```

## math.sin
Sine (radians).

```dil
%r = math.sin %x : f64
```

## math.cos
Cosine (radians).

```dil
%r = math.cos %x : f64
```

## math.tan
Tangent (radians).

```dil
%r = math.tan %x : f64
```

## math.asin
Inverse sine.

```dil
%r = math.asin %x : f64
```

## math.acos
Inverse cosine.

```dil
%r = math.acos %x : f64
```

## math.atan
Inverse tangent.

```dil
%r = math.atan %x : f64
```

## math.sinh
Hyperbolic sine.

```dil
%r = math.sinh %x : f64
```

## math.cosh
Hyperbolic cosine.

```dil
%r = math.cosh %x : f64
```

## math.tanh
Hyperbolic tangent.

```dil
%r = math.tanh %x : f64
```

## math.asinh
Inverse hyperbolic sine.

```dil
%r = math.asinh %x : f64
```

## math.acosh
Inverse hyperbolic cosine.

```dil
%r = math.acosh %x : f64
```

## math.atanh
Inverse hyperbolic tangent.

```dil
%r = math.atanh %x : f64
```

## math.erf
The error function.

```dil
%r = math.erf %x : f64
```

## math.erfc
`1 - erf(x)`.

```dil
%r = math.erfc %x : f64
```

## math.floor
Rounds down to a whole number.

```dil
%r = math.floor %x : f64
```

## math.ceil
Rounds up to a whole number.

```dil
%r = math.ceil %x : f64
```

## math.trunc
Rounds toward zero.

```dil
%r = math.trunc %x : f64
```

## math.round
Rounds to the nearest whole number, halves away from zero.

```dil
%r = math.round %x : f64
```

## math.roundeven
Rounds to the nearest whole number, halves to even.

```dil
%r = math.roundeven %x : f64
```

## math.atan2
The angle of the point `(y, x)`, in the right quadrant.

```dil
%r = math.atan2 %x, %y : f64
```

## math.powf
A float to a float power.

```dil
%r = math.powf %x, %y : f64
```

## math.copysign
The size of the first value with the sign of the second.

```dil
%r = math.copysign %x, %y : f64
```

## math.fpowi
A float to an integer power.

```dil
%r = math.fpowi %x, %a : f64, i32
```

## math.fma
Fused multiply and add: `a * b + c` with one rounding.

```dil
%r = math.fma %x, %y, %x : f64
```

## math.absi
Absolute value of an integer.

```dil
%r = math.absi %a : i32
```

## math.ctlz
Number of leading zero bits.

```dil
%r = math.ctlz %a : i32
```

## math.cttz
Number of trailing zero bits.

```dil
%r = math.cttz %a : i32
```

## math.ctpop
Number of one bits.

```dil
%r = math.ctpop %a : i32
```

## math.bswap
Reverses the order of the bytes.

```dil
%r = math.bswap %a : i32
```

## math.ipowi
An integer to an integer power.

```dil
%r = math.ipowi %a, %b : i32
```

## math.isnan
Is the value not a number?

```dil
%r = math.isnan %x : f64
```

## math.isinf
Is the value infinite?

```dil
%r = math.isinf %x : f64
```

## math.isfinite
Is the value neither infinite nor NaN?

```dil
%r = math.isfinite %x : f64
```

## math.isnormal
Is the value a normal number (not zero, subnormal, infinite or NaN)?

```dil
%r = math.isnormal %x : f64
```
