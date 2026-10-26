# From text to IR: the converter

`parser::convert::convert` turns the lossless CST into a `Module` (ops, regions, blocks, values) plus
interned types and attributes in the `Context`. `dark --dump-ir file.dil` runs it and prints the
result in the generic form.

```text
$ dark --dump-ir f.dil
%r = "arith.addi"(%a, %b) {k = 1} : (i32, i32) -> (i32)
```

## What it does

| Input | Result |
|---|---|
| `!t = type;` `#a = attr;` | collected up front, converted on first use, **never stored**: every use is replaced by what it stands for |
| types | interned: equal types are one `TypeId` (`i32` through an alias or spelled out) |
| attributes | interned `AttrId`s; dictionaries merge `<{props}>` and `{attrs}` into one (the attribute wins) |
| `dense<…> : T` | elements packed into one blob; a list of equal elements is a splat |
| `%r:2`, `%r#1` | a result group: values named `r#0`, `r#1`; `%r` alone is `r#0` |
| a use before its definition | a placeholder, adopted by the definition; the op's type signature gives it its type |
| `^bb1` | blocks of a region are created first, so branches can go forward |
| `module @m { … }` | a `builtin.module` op, a symbol table |
| `@pair<i32>` in a type | the `type.def` body with the arguments substituted (see `stdlib`) |
| `loc(#alias)` | the location the alias `#alias = loc(…)` stands for |
| `'a'` | the code point, an integer |
| `tensor<*xf32>` | an unranked tensor (also `memref<*x…>`) |
| `sparse<[[0, 0]], [1.5]> : T` | indices and values, checked against the rank |
| `sym_name = "f"` | the op defines symbol `@f` (see Symbols) |

## Checks

Operand count and types against the op's signature (`E051`, `E052`), result count (`E085`),
undefined and duplicate values (`E054`, `E053`), unknown and duplicate block labels (`E079`,
`E077`), unresolved and duplicate symbols (`E063`, `E064`), unknown types and shapes (`E096`, `E097`), `dense` element count and range (`E099`,
`E089`), alias cycles (`E062`). A mistake is reported once and the rest of the file is still
converted.

## Locating an error

A diagnostic marks the whole construct it is about, not its first token: a block label (`^next`),
an operand (`%value`), the written name of an op (`arith.addi`), a type, the part of `@a::@b` that
did not resolve. Converter code reports at a node (`Converter::loc`), and `OpConv::error` at the op's
own position marks its name.

## Not converted yet

- **Custom syntax of a dialect without a converter**: `E098` says so. The generic form always
  converts.
- Dialect attributes and types of a dialect that does not interpret them are kept generically
  (`name` + a list of parameter attributes).
- `dense` of other than 1..64 bit integers and `f32`/`f64`; asm clobbers are recorded as written,
  not inferred from the body.

## Round trip

The dump is valid input. Dumping, reparsing and converting again reaches the same text; the test
suite (`testing/convert.rs`) checks this for every construct above.

## Custom syntax: the dialect hook

A dialect that parses its own syntax (`IrCstParser::parse_op`) converts it with `IrConverter`
(`IrDialect::as_converter`). The hook reads the CST it produced and builds the op through
`OpConv`, which has the same building blocks the generic form uses.

```rust,ignore
impl IrConverter for MyDialect {
    fn convert_op(&self, cx: &mut OpConv, name: &str) -> ConvertResult {
        match name {
            // %r = my.add %a, %b : i32
            "my.add" => {
                let Some(ty) = cx.colon_type() else { return ConvertResult::Success };
                if let Some(list) = cx.find(NodeKind::OperandList) {
                    cx.operands(list, Some(ty));   // resolved, type checked, forward refs typed
                }
                cx.results(&[ty]);                  // binds `%r`; call after operands and regions
                ConvertResult::Success
            }
            _ => ConvertResult::Skip,               // reported as unsupported
        }
    }
}
```

| `OpConv` | Does |
|---|---|
| `find`, `find_all`, `nodes`, `tokens`, `children`, `token_text`, `name_text` | read the CST |
| `ty`, `types`, `colon_type`, `colon_types`, `attr`, `type_of`, `intern_type` | types and attributes |
| `operand`, `operands`, `successor` | operands (against the SSA scopes) and branch targets |
| `region`, `region_with(node, kind, entry_args)` | regions; `entry_args` are block arguments such as an induction variable |
| `attrs_from`, `set_attr`, `typed_attr`, `str_attr` | the attribute dictionary |
| `rename`, `add_flags`, `set_sym_name`, `set_payload` | op name, flags, the symbol it defines, dialect data |
| `results(&types)` | defines the result values from the `%r =` list |
| `error`, `unsupported` | diagnostics |

The core appends the op to its block and converts a trailing `loc(...)`. An op written in custom
syntax and the same op written in the generic form convert to the same IR, which the tests check.

## Symbols

An op defines a symbol when it sets one (`module @m`, a dialect's `set_sym_name`) or carries a
`sym_name = "f"` string attribute (the generic form). It lives in the nearest enclosing *symbol
table*: an op whose dialect says so through `IrDialect::op_flags` (`SYMBOL_TABLE`; the module root
and `module` are tables).

- `@a` is looked up in the **nearest table only**, not in outer ones. `@a::@b` finds `@a` there,
  then `@b` inside the table `@a`. A reference may come before its definition.
- A repeated name in one table is `E064` at the second definition, with a note at the first.
- A name nobody defines is `E063`, with a did-you-mean when a close name exists in that table. A
  path through something that is not a table says so.
- A reference through an attribute alias is checked at every use of the alias, from the place it is
  used.
- The result stays on the module: `module.symbols.resolved()` lists every reference and the op it
  names (`None` when unresolved), `lookup(table, name)` and `names(table)` read the tables. Later
  passes (call graph, symbol DCE) use these instead of resolving again.

References in types (`@matrix<i32, 4>`, a `type.def` application) are not converted yet, so they
are not resolved yet either.
