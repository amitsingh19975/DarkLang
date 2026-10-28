# Declarative op descriptions

An op can be described once, as data, instead of by a parser, a converter and a printer written
by hand. `parser::declarative` interprets the description for all three, so they agree by
construction. `arith`'s binary ops and `negf`, all of `any`, and all of `ptr` but `ptr.to_memref` are
described this way (`dialects/*/specs.rs`); `testing/declarative.rs` has a small dialect that uses
every feature.

```text
static ADDI: OpSpec = OpSpec {
    name: "arith.addi",
    operands: &[OperandSpec { name: "operands", arity: Arity::Exactly(2),
                              constraint: Constraint::IntLike, ty: TypeRule::Free }],
    results: &[ResultSpec { name: "result", ty: TypeRule::Same("operands"), constraint: Constraint::Any }],
    format: "$operands attr-dict : type($operands)",
    flags: OpFlags::PURE, hidden: &[], type_attrs: &[],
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
(`Index`, `I1`, `Ptr`, `AnyTy`). `Constraint` says what an entry must be (`IntLike`, `FloatLike`,
`I1Like`, `Index`, `Ptr`, `Memref`, `AnyValue`, `Sized`, `Boxable`), checked once per entry (`E051`),
where a type parameter counts as what its trait allows. `Sized` and `Boxable` report with a message of
their own (`E162`, `E160`: `Constraint::custom_diag`). A result has a constraint too, for a type the
format writes. An operand group with a fixed count reports a wrong one as `E052`.

A type that belongs to no value is a `TypeAttrSpec`: `ptr.offset %p, %n : i32` steps over `i32`s, and
`any.is %a : any to i32` asks about one. The format names it `type($elem)`; it is kept in the
attribute the spec names and hidden from `attr-dict`.

## Using it

The dialect implements `Declarative::spec(name)` and calls `parse`, `convert` and `dump` from its
`parse_op`, `convert_op` and `dump` for the names it has a spec for. Anything the format cannot say
(`arith.constant`, comparisons with a predicate, `scf`'s regions, `ptr.to_memref` whose operand count
follows its result type) stays hand written beside it; a dialect whose ops are all described writes
`declarative_dialect!(Dialect, specs::find)` for the parser and converter and `dump_item` for the
printer;
`dump` returns `None` for an op that does not have the described shape, which prints generically.
