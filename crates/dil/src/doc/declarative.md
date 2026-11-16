# Declarative op descriptions

An op can be described once, as data, instead of by a parser, a converter and a printer written
by hand. `parser::declarative` interprets the description for all three, so they agree by
construction. `arith`'s binary ops and `negf`, and the memory ops of `llvm` (`load`, `store`, `ptrtoint`, `inttoptr`, `mlir.zero`), are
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
(`Index`, `I1`, `Ptr`). `Constraint` says what an entry must be (`IntLike`, `FloatLike`,
`I1Like`, `Index`, `Ptr`, `Memref`, `Sized`), checked once per entry (`E051`),
where a type parameter counts as what its trait allows. `Sized` reports with a message of its own
(`E162`: `Constraint::custom_diag`). A result has a constraint too, for a type the
format writes. An operand group with a fixed count reports a wrong one as `E052`.

A type that belongs to no value is a `TypeAttrSpec`: `llvm.getelementptr %p[%n] : (!llvm.ptr, index) -> !llvm.ptr, i32` steps over `i32`s. The format names it `type($elem)`; it is kept in the
attribute the spec names and hidden from `attr-dict`.

## Using it

The dialect implements `Declarative::spec(name)` and calls `parse`, `convert` and `dump` from its
`parse_op`, `convert_op` and `dump` for the names it has a spec for. Anything the format cannot say
(`arith.constant`, comparisons with a predicate, `scf`'s regions) stays hand written beside it; `dump_item` prints from a spec lookup in a dialect's `dump`.
`dump` returns `None` for an op that does not have the described shape, which prints generically.
