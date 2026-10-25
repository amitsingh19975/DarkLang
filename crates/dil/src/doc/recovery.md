# Error recovery

The CST parser **always produces a complete tree and always terminates**. A test fuzzes this by
parsing every prefix, every single-character deletion and every single-character insertion of a
corpus of valid programs, and checks that no token is lost, duplicated or reordered.

## Model

Recovery is ambient state, not an argument.

- `Parser::scope(set, f)` adds tokens to the **recovery set** while `f` runs. Every delimited
  construct adds its closer (`}`, `]`, `)`, `>`), so a failure inside resyncs to the *nearest*
  enclosing closer.
- `Parser::with_statement_start(pred, f)` adds a lookahead predicate for statement lists. A token set
  cannot say "an operation starts here" (an identifier is also an operand); the predicate can
  (`at_statement_start` for ops and labels, line starts for asm bodies).
- `at_recovery()` is true at EOF, at a token in the set, or where the predicate holds.

## Primitives

| Call | Does |
|---|---|
| `expect(k)` | consume `k`, or report it missing and consume nothing |
| `err_node(what)` | an `Error` node for something missing; swallows one stray token unless a parent needs it |
| `err_bump(what)` | report, then wrap one token in `Error` unless a parent needs it |
| `err_skip(what, until)` | report, always consume at least one token, skip on to `until` or the next recovery point |
| `recover(extra)` | skip junk into one `Error` node |
| `delimited(close, sep, elem)` | `elem (sep elem)* sep? close`, with forced progress |
| `repeat(stop, body)` | loop that consumes a token every iteration or stops |
| `nested(f)` | one recursion level deeper; past 128 it is one error, never a stack overflow |

A missing separator is reported without consuming anything, so parsing continues with the next
element; a missing closer is left to the enclosing construct.

## Rules for writing loops

1. Never write `while !p.at(x)`. Use `delimited` or `repeat`.
2. Every recursive rule goes through `nested`.
3. A rule that fails returns a node anyway; callers do not branch on success.
4. Do not consume a token a parent may be waiting for; `err_node` and `err_bump` already check.

A plugin that only uses the helpers cannot hang the parser or overflow its stack.

## Diagnostics discipline

- **One mistake, one diagnostic.** After a diagnostic the parser is in *panic mode*: further reports
  are dropped until a token is consumed normally.
- **A cap.** After 100 diagnostics in a file the rest are dropped, with one "too many errors" notice.
  This also bounds the cost of rendering them on huge broken inputs.
- **Errors at end of file** are reported at the last real token (the end-of-file token has no span to
  draw).
- **Lexer repairs.** An unbalanced bracket is repaired by the lexer, so one mistake there can show the
  lexer's diagnostic and none from the parser.
- **Help.** The innermost `syntax_scope` decides the `syntax:` help box.

## What is not checked here

Names and types are not resolved, arities are not compared, and nothing is verified. The CST is a
syntax tree; the converter and verifier report meaning, using the token each node keeps.
