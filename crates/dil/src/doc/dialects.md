# Writing a dialect

A dialect is registered with the context and gives the CST parser two things: **names it owns**
and **parsers for the syntax of those names**. The parser core handles everything else.

```rust,ignore
#[derive(Debug, Default)]
pub struct MyDialect;

impl IrDialect for MyDialect {
    fn name(&self) -> &'static str { "my" }
    fn match_rules(&self) -> &'static [MatchRule] { &[MatchRule::Prefix("my.")] }
    fn valid_ops(&self) -> &'static [&'static str] { &["my.add", "my.if"] }   // did-you-mean
    fn init_store(&self, ctx: &Context) { let _ = ctx.extension::<MyStore>(); }
    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> { Some(self) }
}
```

Register it in `builtins()` (`parser/ir/dialect/mod.rs`) or with `ctx.register_dialect(...)`.
`MatchRule` is `Exact`, `Exacts`, `Prefix`, `Prefixes`. `ctx.extension::<T>()` is a typed, lazily
created, per-context store for the dialect's own data (`T: Default + Send + Sync`).

## The three hooks (`IrCstParser`)

| Hook | Called for | Return |
|---|---|---|
| `parse(p, name, ctx)` | an attribute or type `name` (after the name), `ctx` = `AttrAlias`, `AttrValue` or `TypeInner` | `Success`, or `Skip` to let the core parse a generic `<...>` |
| `parse_op(p, name)` | the custom syntax of op `name` (after the name) | `Success`, or `Skip` for an unknown name |
| `op_syntax(name)` | help to attach to every diagnostic inside that op | `Option<fn() -> AnnotatedString>` |

A hook parses; it does not validate meaning. Problems are reported through the parser and show up
as `Error` nodes; there is no failure result. Whatever it consumes must be balanced and it must make
progress: use the helpers below, which guarantee that.

## Parser helpers

Everything returns a `CompletedMarker` (a node) and reports problems itself.

| Group | Helpers |
|---|---|
| cursor | `peek`, `nth`, `at`, `nth_at`, `at_eof`, `bump`, `bump_any`, `eat`, `expect`, `expect_kw`, `opt_keyword`, `cur_text`, `nth_text`, `pos` |
| spacing | `glued` (no whitespace before the current token), `glued_nth(n)`, `at_line_start` |
| nodes | `start` -> `Marker`, then `complete(kind)` / `complete_op(..)` / `abandon`; `CompletedMarker::precede` wraps a finished node |
| values | `value_use`, `value_def`, `operands`, `operands_in(open, close)` |
| types | `ty`, `types`, `colon_type`, `colon_types`, `opt_result_types` |
| attributes | `attr_value`, `attr_value_untyped`, `attr_params`, `attr_dict`, `opt_attr_dict`, `opt_attributes`, `brace_kind` |
| structure | `region`, `successor`, `param_list`, `symbol_ref`, `visibility`, `loc_rest` |
| expressions | `expr(&dyn ExprGrammar)`, `expr_bp(g, min_bp)` |
| asm | `asm_body(&dyn AsmArch)`, `asm_operand(arch)`, `asm_reg(arch)` |
| lists | `delimited(close, Some(sep), elem)`, `repeat(stop, body)` |
| recovery | `scope(set, f)`, `with_statement_start(pred, f)`, `nested(f)`, `err_node`, `err_bump`, `err_skip`, `recover`, `at_recovery`, `err_expected`, `err_expected_one_of` |
| diagnostics | `syntax_scope(help, f)`, `emit_unknown_op`, `err_unknown_asm_arch`, `err_duplicate_alias` |

### A custom op

```rust,ignore
fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        // %c = my.cmp slt, %a, %b : i32
        "my.cmp" => {
            p.expect(Identifier);   // predicate keyword
            p.expect(Comma);
            p.operands();           // %a, %b
            p.opt_attr_dict();      // {..} or #{..}: safe before a region
            p.colon_type();
        }
        // my.for %i = %lb to %ub step %s { ... }
        "my.for" => {
            p.value_def(); p.expect(Eq); p.value_use();
            p.expect_kw("to"); p.value_use();
            if p.opt_keyword("step") { p.value_use(); }
            p.region();
        }
        _ => return CstParserResult::Skip,
    }
    CstParserResult::Success
}
```

### Expressions

Implement `ExprGrammar` (`parser/cst/expr.rs`) and call `p.expr(&grammar)`. Operators are given by precedence
level; higher binds tighter:

```rust,ignore
fn infix(&self, p: &Parser) -> Option<Infix> {
    Some(match p.peek() {
        Plus | Minus => Infix::left(1, 1),     // level 1, left associative, one token
        Star         => Infix::left(2, 1),
        Caret        => Infix::right(4, 1),    // right associative
        _ => return None,
    })
}
fn prefix(&self, p: &Parser) -> Option<Prefix>   { p.at(Minus).then(|| Prefix::new(3)) }
fn postfix(&self, p: &Parser) -> Option<Postfix> { p.at(Bang).then(|| Postfix::new(5, 1)) }
fn atom(&self, p: &mut Parser) -> Option<CompletedMarker> { /* literal or name */ }
fn stops(&self) -> TokenSet { /* , ) > ... */ TokenSet::EMPTY }
```

`postfix_rest(p, op)` parses what follows a postfix operator (an index `[expr]`), `paren()` changes or
disables the built-in `( expr )`, and `infix_node` / `prefix_node` / `postfix_node` change the node
kinds. Nesting is limited to 128 and every loop iteration consumes a token. Tree shapes:
`InfixOp [lhs, op, rhs]`, `PrefixOp [op, operand]`, `PostfixOp [lhs, op, rest]`, `Paren`.

## Syntax help

`p.syntax_scope(help, |p| ...)` attaches a `syntax:` box to every diagnostic reported inside. The
innermost scope wins (a missing type shows the type's help, a missing `:` shows the op's). Build
the text with `AnnotatedString::builder()` and its `.syntax(|s| s.keyword(..).value(..))` roles; one
row per part reads best (see `asm.block`'s help).

## Test dialect

`testing/dialect.rs` defines a `test` dialect exercising every helper (ops, attributes, types, an
expression grammar). It is the best template, and it is registered in every test harness parse.

## Generic symbols

A dialect that defines generic functions or type constructors uses two parser helpers:

| Helper | Parses |
|---|---|
| `p.generic_args()` | `<i32, 16>` after a `symbol_ref`; an `@sym<…>` argument is a type application |

Parameters are scoped to the symbol. In type position, `@matrix<i32, 4, 4>` is a `SymbolType`: a
reference to a `type.def` symbol (a symbol with identity, so it can be recursive) applied to
arguments. Plain `!name = type` aliases stay non-parametric macros that are replaced at conversion.
The CST does not decide whether a constraint such as `integer` is a trait or a type; the converter
does.

## Converting custom syntax to IR

Next to `IrCstParser`, a dialect implements `IrConverter` (`as_converter`) to build IR from the tree
its parser made; see [`converter`](crate::doc::converter). The builtin dialect converts `module`; the
test dialect (`testing/dialect.rs`) converts a dozen ops as worked examples (binary, const, load,
branches, a loop with an induction variable, a region).


`llvm.load`, `llvm.store` and the atomics (`llvm.atomicrmw`, `llvm.cmpxchg`) take `{alignment = N}`: the address is a multiple of N bytes (a power of two, 1 for any address). Without it the address is aligned as its type is; an atomic access cannot be less aligned (`E186`). `memref.load` and `memref.store` pass it on when they lower.

## Checklist when adding an op to a dialect

Every new dialect op must be wired end-to-end across all five layers:

1. **Dialect & Syntax (`crates/dil/src/parser/dialects/<d>/`)**:
   - Register the op name in `OPS` (`valid_ops`) and set its `op_flags`.
   - Implement parsing (`cst_parser.rs`, plus `op_syntax` for syntax-error boxes), conversion & verification (`convert.rs`), pretty-printing (`dump.rs`), and builder helpers (`crates/dil/src/builder/dialects/`) if the dialect exposes a Rust builder trait.
   - Add round-trip parse/convert/dump + negative validation tests in `crates/dil/src/testing/convert.rs`.
2. **VM Execution (`crates/dil`)**:
   - Add a lowering pattern in `lowering_patterns("llvm", ...)` (or direct VM execution hook) and ownership classification in `parser/passes/ownership/` if the op produces/consumes handles.
   - Add a runtime VM test in `crates/dil/src/vm/tests.rs`.
3. **MLIR Lowering & JIT (`crates/dil` + `crates/mlir`)**:
   - Either list the op in `MLIR_OPS` (handling any attribute rewrites/stripping in `mlir_op_attrs`) or convert it directly in `mlir_convert` / `mlir_patterns` so `check-mlir` reports no fallback warning (`E190`).
   - Add a lowering test in `crates/mlir/src/lowering_tests.rs` (enforced by `<dialect>_ops_lower` and `every_op_has_a_case`) and an execution agreement case in `the_ops_lowered_for_mlir_agree_with_the_vm`.
4. **LSP Support (`DialectLsp` + `crates/lsp`)**:
   - Add hover documentation in `DialectLsp::hover_op`, any keyword/attribute completions in `DialectLsp::completions`, and parameter hints in `DialectLsp::signature_help`.
   - Add integration assertions (hover, completions, signature help, diagnostics) in `crates/lsp/tests/lsp_integration.rs`.
5. **Documentation (`crates/dil/src/doc/`)**:
   - Update the dialect's `mod.rs` syntax summary and the relevant reference docs (`stdlib.md`, `verify.md`, etc.).
