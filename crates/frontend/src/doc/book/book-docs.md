# Documentation

Documentation is written in the source, as comments in Markdown, and `dark doc` turns it into a searchable site.

## Doc comments

| Comment | Documents |
|---|---|
| `///` | the declaration below it |
| `//!` | the whole file, written at its top |
| `//` | nothing, an ordinary comment |

```dark
use std.io.{ println }

//! Helpers for counting.

/// Returns twice `n`.
///
/// Use [`half`] to go the other way.
double :: fn(n: i64) -> i64 = n * 2

/// Halves a number, rounding toward zero.
half :: fn(n: i64) -> i64 = n / 2

main :: fn() { println(f"{half(double(21))}") }
```

```output
21
```

The first paragraph is the summary shown in lists. Use headings such as `# Examples`, `# Errors` and `# Panics` for the rest. On every `@unsafe` function, add a `> [!SAFETY]` note saying what the caller must guarantee.

## Parameters, results and fields

A `///` goes wherever the thing it describes is written. Put the parameters on lines of their own, and each takes a comment above it. So does the result, with `->` starting its line. Fields of a named tuple, of a struct and the variants of an enum are documented the same way.

```dark
use std.io.{ println }

/// Scales a length and keeps it within a limit.
clampScale :: fn(
    /// The length in pixels.
    value: f64,
    /// What to multiply it by.
    factor: f64 = 2.0,
    /// The largest result allowed.
    limit: f64,
)
    /// The scaled length, never above `limit`.
    -> f64 {
    scaled := value * factor
    return if scaled > limit { limit } else { scaled }
}

/// The smallest and largest of two numbers.
bounds :: fn(a: i64, b: i64)
    -> (
        /// The smaller one.
        low: i64,
        /// The larger one.
        high: i64,
    ) {
    return if a < b { (low = a, high = b) } else { (low = b, high = a) }
}

/// How a window is drawn.
Style :: struct {
    /// Corner radius in pixels.
    radius: f64 = 4.0,
}

main :: fn() {
    r := bounds(9, 4)
    println(f"{clampScale(30.0, limit = 50.0)} {r.low} {r.high} {Style.{}.radius}")
}
```

```output
50 4 9 4
```

The page for the function then has a **Parameters** table with each name, type, default and comment, a **Returns** section, and a **Return Fields** table for a named tuple. A `# Returns` heading in the main comment does the same job as the comment on `->`; writing both is reported by `--check-docs`.

## Links

``[`name`]`` links to another declaration, and ``[text][`name`]`` gives the link its own words.

## Examples that are tested

A fenced `dark` block in a doc comment is a test. Run them all with:

```bash
dark lib.dk --doctest
```

```text
/// Returns twice the number.
///
/// ```dark
/// assert(double(2) == 4)
/// ```
double :: fn(n: i64) -> i64 = n * 2
```

The word after `dark` says what should happen:

| Fence | The block |
|---|---|
| `dark` | compiles and runs |
| `dark check` | compiles, and is not run |
| `dark error` or `dark error(E270)` | fails to compile, with that code |
| `dark panic` or `dark panic("text")` | stops with a panic |
| `dark exit(1)` | ends with that status |
| `dark ignore` | is skipped |

`--doctest-filter NAME` runs only the tests whose name contains `NAME`.

## Checking the comments

```bash
dark lib.dk --check-docs
```

This warns about a `///` that documents nothing, a misplaced `//!`, a repeated return section, a bad `@doc` attribute, and a link that leads nowhere.

## Attributes

| Attribute | Effect |
|---|---|
| `@doc(hidden)` | leaves the declaration out of the site |
| `@doc(opaque)` | documents a type but not its fields or variants |
| `@doc(include = "file.md")` | takes the text from a Markdown file |

## Building the site

```bash
dark doc
```

In a project this documents your packages, and outside one, or with `--std`, the standard library. It opens the result in the browser, together with this guide and the tutorial.

| Flag | Effect |
|---|---|
| `--no-open` | write the site only |
| `--doc-out DIR` | choose the folder |
| `--std` | document the standard library |
| `--doc-format html\|md\|json` | choose the format |

For single files, `dark lib.dk --doc DIR` does the same.
