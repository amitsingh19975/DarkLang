# Declarative op descriptions

An op can be described once, as data, instead of by a parser, a converter and a printer written
by hand. `parser::declarative` interprets the description for all three, so they agree by
construction. `arith`'s binary ops and `negf` are described this way (`dialects/arith/specs.rs`);
`testing/declarative.rs` has a small dialect that uses every feature.

```text
static ADDI: OpSpec = OpSpec {
    name: "arith.addi",
    operands: &[OperandSpec { name: "operands", arity: Arity::Exactly(2),
                              constraint: Constraint::IntLike, ty: TypeRule::Free }],
    results: &[ResultSpec { name: "result", ty: TypeRule::Same("operands") }],
    format: "$operands attr-dict : type($operands)",
    flags: OpFlags::PURE, hidden: &[],
};
```

## The format

| element | meaning |
|---|---|
| `$name` | the operand entry `name`: one value, or a comma separated list |
| `type($name)` | the type of the operand entry or result `name` |
| `attr-dict` | an optional `{attributes}` (all but the `hidden` ones) |
| `: , -> ( ) [ ] < > =` | that token |
| any other word | that keyword (`to`, `into`) |

Spacing in the format is the spacing printed: `$m[$idx]` prints `%m[%i]`, `$m [ $idx ]` prints
`%m [ %i ]`. A `:` followed by `type(...)` elements (with keywords or commas between them) is the
type clause, one `TypeSign` node: `: type($in) to type($out)`.

## Types

`TypeRule` says where a type comes from: written in the format (`Free`), the same as another entry
(`Same`), `i1` shaped like another (`BoolLike`), the element of a shaped one (`Element`), or fixed
(`Index`, `I1`). `Constraint` says what an entry must be (`IntLike`, `FloatLike`, `I1Like`, `Index`),
checked once per entry (`E051`), where a type parameter counts as what its trait allows. An
operand group with a fixed count reports a wrong one as `E052`.

## Using it

The dialect implements `Declarative::spec(name)` and calls `parse`, `convert` and `dump` from its
`parse_op`, `convert_op` and `dump` for the names it has a spec for. Anything the format cannot say
(`arith.constant`, comparisons with a predicate, `scf`'s regions) stays hand written beside it;
`dump` returns `None` for an op that does not have the described shape, which prints generically.
