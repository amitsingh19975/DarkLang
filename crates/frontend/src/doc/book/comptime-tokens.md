# Token streams

A `TokenStream` is source text cut into words, with brackets already matched. Use it when a piece of code, or text in another notation, has to be read or rewritten piece by piece. It exists only while compiling.

## Reading text

`TokenStream.lex` cuts up any text with Dark's own lexer. A whole `(...)`, `[...]` or `{...}` is one item, and comments are kept aside.

```dark
use std.io.{ println }
use std.core.syntax.{ TokenStream }

countNames :: fn(src: str) -> usize {
    n: usize = 0
    for tree in TokenStream.lex(src).trees() {
        match tree {
            .ident(_) => n += 1,
            _ => {},
        }
    }
    return n
}

ITEMS :: TokenStream.lex("main() { return 0 }").len()
NAMES :: countNames("x = f(y) // done")

main :: fn() {
    println(f"{ITEMS} {NAMES}")
}
```

```output
3 2
```

`ITEMS` counts three things: `main`, `()` and `{ ... }`. `NAMES` counts `x` and `f` only: `y` is inside the parentheses, so it belongs to that group.

## What is in a stream

`trees()` returns the items, each a `TokenTree`:

| Case | Holds |
|---|---|
| `.ident(token)` | a name or keyword |
| `.punct(token)` | an operator or punctuation |
| `.literal(token)` | a number, string or character |
| `.group(delimiter, stream)` | the stream inside a pair of brackets |

A `Token` answers `text()`, `kind()`, `span()` and `spacing()`, and `isIdent(name)`, `isKeyword(name)` and `isPunct(text)`. `spacing()` tells `->` from `- >`: the `-` of an arrow is `.joint`, touching what follows.

A stream has `len`, `isEmpty`, `at(i)` (an `Option`), `slice(start, end)`, `append`, `comments`, `allTokens` and `text`, which writes it back out.

## Building code

`Token.ident`, `keyword`, `punct`, `number`, `string` and `charLit` make tokens, `push` adds one, and `toCode()` turns the stream into `Code`:

```dark
use std.io.{ println }
use std.core.syntax.{ Code, TokenStream, Token }

answer :: fn() -> Code {
    return TokenStream.empty()
        .push(.literal(Token.number("40")))
        .push(.punct(Token.punct("+")))
        .push(.literal(Token.number("2")))
        .toCode()
}

main :: fn() {
    sum := #insert(answer())
    println(f"{sum}")
}
```

```output
42
```

## Rewriting what the caller wrote

A `Code` parameter arrives unevaluated, and `tokenStream()` opens it up. This one replaces the name `a` with `b`:

```dark
use std.io.{ println }
use std.core.syntax.{ Code, TokenStream, TokenTree, Token }

withB :: fn(expr: Code) -> Code {
    out := TokenStream.empty()
    for tree in expr.tokenStream().trees() {
        next := match tree {
            .ident(t) => if t.isIdent("a") { TokenTree.ident(Token.ident("b")) } else { tree },
            _ => tree,
        }
        out = out.push(next)
    }
    return out.toCode()
}

main :: fn() {
    a := 1
    b := 10
    r := withB(a + 5)
    println(f"{r}")
}
```

```output
15
```

Only the top level is walked here. To reach inside brackets, call the same function on a `.group`'s stream.

`expr.tokens()` gives the same tokens as one flat list.

## Highlighting

A token can carry how an editor should colour it, with `withSemantic(.keyword)` and `withModifier(.declaration)`, and `semanticTokens()` lists the result. The library also describes `"""lang ... """` blocks for embedding other languages; the parser does not accept them yet.
