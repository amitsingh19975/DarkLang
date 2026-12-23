# Cheat sheet

## Declarations

```text
name :: value                       constant
name := value                       variable
name: Type = value                  variable with a type
f :: fn(a: i64) -> i64 = a          function
S :: struct { x: i64 = 0 }          struct
E :: enum { a, b(i64) }             enum
T :: trait { m :: fn(self) }        trait
extend S: T { ... }                 implement
```

## Types

```text
i1 … i65535   u1 … u65535   isize usize   f16 f32 f64 f128   bool char str ()
FixedArray(T, 3)    fixed array          Slice(T)     slice
(A, B)  tuple                (x: A)  named tuple
?T      Option(T)            T ! E   Result(T, E)
Vec(T)  Dict(K, V)  Box(T)   fn(A) -> B
```

## Flow

```text
if c { } else if d { } else { }
for x in xs { }        for inout x in xs { }        for i in 0..n { }
while c { }            for { break }
match v { .a => 1, x if x > 0 => 2, _ => 0 }
if v is .some(x) { }
for x in xs outer@{ break@outer }
defer cleanup()
```

## Modes

```text
x: T          read (in)
x: inout T    change, pass &x
x: out T      fill, pass &x
x: move T     take, pass move x
```

## Errors

```text
value?                 pass the error up
value ?? fallback      use a fallback
value ?? { |e| ... }   handle it
return .err(reason)
```

## Compile time

```text
#run expr              run now
#if c { } else { }     choose now
#for x in list { }     unroll
#code { }              quote
#insert(e)             splice
#[tag(...)]            attribute
T.Info                 type information
```
