# Lexical structure

## Source

A source file is UTF-8 text. Whitespace separates tokens and is otherwise ignored, with one
exception: an assembly body ends each instruction at a newline (see [`asm`](crate::doc::asm)).
`//` starts a comment that runs to the end of the line. Comments are not part of the CST (yet:
keeping them as trivia is planned for a formatter).

## Tokens

| Kind | Spelling |
|---|---|
| identifier | `[A-Za-z_][A-Za-z0-9_]*` (a dotted name is several tokens, see below) |
| integer | `42`, `0xff`, `0b1010`, `0o17`, with `_` separators: `1_000_000` (arbitrary size) |
| float | `2.5`, `1e10`, `1.5e-3`, hex floats |
| string | `"text"` with escapes |
| char | `'c'` |
| bool | `true`, `false` |
| punctuation | `( ) { } [ ] < > <= >= , : :: = -> => ; ? ... $ . @ ! ^ # _ " ' - + * /` |
| special | file start, file end, error |

Numbers have no sign: `-1` is a `-` token and an integer. Integer width is not part of the
token; it comes from a type (`1 : i32`) or from context.

`==` is **two** `=` tokens: affine set constraints accept `= =` as equality.

## Dotted names

The lexer does not know dots inside names. `affine.map`, `a.b.c` and `ld.global.v4.f32` are
identifiers separated by `.` tokens; the parser joins them where a name is expected
(`parse_value_name`, asm mnemonics, dialect names). Between the tokens there is no whitespace, which
the parser can check (`Parser::glued`).

## Glued tokens

Several constructs are written without spaces and lex as small pieces. The CST keeps the pieces
exactly as written inside one node, and the owner of the text (an arch table, the converter) splits
and validates it later:

| Spelling | Tokens | Node |
|---|---|---|
| `4x8xf32` | `4` `x8xf32` | `ShapeDims` |
| `4x?xf32` | `4` `x` `?` `xf32` | `ShapeDims` |
| `v0.4s` | `v0` `.` `4` `s` | `RegName` |
| `ld.global.v4.f32` | `ld` `.` `global` `.` `v4` `.` `f32` | `Name` |
| `#1.5` | `#` `1` `.` `5` | `Literal` |
| `1b` | `1` `b` | `Name` (a label reference) |
| `%r#1` | `%` `r` `#` `1` | `ValueUse` |

## Where a float can form

A number written with a `.` is a float only when it starts after whitespace, or after one of
`.`, `->`, `+`, `-`, `(`, `[`, `{`, `<`, `,`, `:`, `=`, `;`, `*`, `/`. After a sigil or a name the dot
is a path separator instead: `#2.5` is the alias name `2 . 5`, and `%arg0.1` is a dotted value name.
So `[1.0, 2.0]`, `<0.5>`, `(1.5)` and `k = 2.5` are floats.

## Brackets are checked by the lexer

An unbalanced `(`, `[` or `{` is reported by the lexer (`E038`/`E039`) and repaired with a
synthesized closer, so the parser sees balanced input. Mismatched brackets therefore often produce
the lexer's diagnostic and no parser diagnostic.

## Invalid numbers

`0x`, `0b2`, `1__0` and similar produce an error token and a diagnostic (`E002`, `E003`, `E001`).
The error token's length is the literal's length in the source.
