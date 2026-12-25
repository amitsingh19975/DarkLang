```dil setup
func.func @example(%z: complex<f64>, %w: complex<f64>, %x: f64, %y: f64, %k: i32)
```

## complex.add
Addition.

```dil
%r = complex.add %z, %w : complex<f64>
```

## complex.sub
Subtraction.

```dil
%r = complex.sub %z, %w : complex<f64>
```

## complex.mul
Multiplication.

```dil
%r = complex.mul %z, %w : complex<f64>
```

## complex.div
Division.

```dil
%r = complex.div %z, %w : complex<f64>
```

## complex.pow
A complex number to a complex power.

```dil
%r = complex.pow %z, %w : complex<f64>
```

## complex.neg
Negation.

```dil
%r = complex.neg %z : complex<f64>
```

## complex.conj
The conjugate: the imaginary part negated.

```dil
%r = complex.conj %z : complex<f64>
```

## complex.sign
The number scaled to length one.

```dil
%r = complex.sign %z : complex<f64>
```

## complex.exp
e to the power of the value.

```dil
%r = complex.exp %z : complex<f64>
```

## complex.expm1
`exp(z) - 1`.

```dil
%r = complex.expm1 %z : complex<f64>
```

## complex.log
Natural logarithm.

```dil
%r = complex.log %z : complex<f64>
```

## complex.log1p
`log(1 + z)`.

```dil
%r = complex.log1p %z : complex<f64>
```

## complex.sqrt
Square root.

```dil
%r = complex.sqrt %z : complex<f64>
```

## complex.rsqrt
One over the square root.

```dil
%r = complex.rsqrt %z : complex<f64>
```

## complex.sin
Sine.

```dil
%r = complex.sin %z : complex<f64>
```

## complex.cos
Cosine.

```dil
%r = complex.cos %z : complex<f64>
```

## complex.tan
Tangent.

```dil
%r = complex.tan %z : complex<f64>
```

## complex.tanh
Hyperbolic tangent.

```dil
%r = complex.tanh %z : complex<f64>
```

## complex.abs
The length (distance from zero).

```dil
%r = complex.abs %z : complex<f64>
```

## complex.angle
The angle from the positive real axis.

```dil
%r = complex.angle %z : complex<f64>
```

## complex.re
The real part.

```dil
%r = complex.re %z : complex<f64>
```

## complex.im
The imaginary part.

```dil
%r = complex.im %z : complex<f64>
```

## complex.atan2
The angle of a pair of complex numbers.

```dil
%r = complex.atan2 %z, %w : complex<f64>
```

## complex.powi
A complex number to an integer power.

```dil
%r = complex.powi %z, %k : complex<f64>, i32
```

## complex.create
Builds a complex number from its two parts.

```dil
%r = complex.create %x, %y : complex<f64>
```

## complex.constant
A complex constant.

```dil
%r = complex.constant [1.0, 2.0] : complex<f64>
```

## complex.eq
Are two complex numbers equal?

```dil
%r = complex.eq %z, %w : complex<f64>
```

## complex.neq
Are two complex numbers different?

```dil
%r = complex.neq %z, %w : complex<f64>
```
