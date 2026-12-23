# Testing and documentation

## Tests

Mark a function with `#[test]`. `assert` shows both sides of a failing comparison.

```dark
use std.testing.{ test, assert }

add :: fn(a: i64, b: i64) -> i64 = a + b

#[test]
addsNumbers :: fn() {
    assert(add(2, 3) == 5)
}
```

```bash
dark test
```

## A block of tests

`#[test]` may also tag a block. Every function in it with no parameters, returning nothing or a `Result`, is a test: they need no tag of their own.

```dark
use std.testing.{ test, assert }

double :: fn(x: i64) -> i64 = x * 2

#[test]
{
    sample :: fn() -> i64 = 21            // returns a number: a helper, not a test

    doubles :: fn() {
        assert(double(sample()) == 42)
    }

    #[test(panics = "boom")]
    fails :: fn() {
        panic("boom")
    }
}
```

`doubles` and `fails` are tests and `sample` is not. A test inside the block can still carry its own `#[test(...)]` for options. The block's declarations belong to this file only, so give helpers names the rest of the file does not use.

## Options

`#[test(slow = true)]` marks a slow test, skipped with `--skip-slow`.

## Documentation examples

Code in doc comments is tested too. See [Documentation](book-docs.html).
