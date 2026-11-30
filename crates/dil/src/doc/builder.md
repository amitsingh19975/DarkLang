# The builder

`dark_lang_dil::builder` makes IR from Rust code instead of from text. It builds the same `Module`
the converter builds, so every pass that reads parsed IR reads built IR, and what is built prints
as source that parses back to the same text (`testing/builder_api.rs` checks every dialect against
the parser's output).

```rust
use dark_lang_dil::builder::prelude::*;

let mut b = Builder::new();
let i64 = b.i64();
b.func("add").arg("a", i64).arg("b", i64).returns(&[i64]).define(|b, a| b.addi(a[0], a[1]));
let text = b.finish().unwrap().text();
assert_eq!(text, "func.func @add(%a: i64, %b: i64) -> i64 {\n  %0 = arith.addi %a, %b : i64\n  func.return %0 : i64\n}\n");
```

Runnable programs are in `crates/dil/examples/`: `builder_basics`, `builder_types` and
`builder_lowlevel` (`cargo run -p dark-lang-dil --example builder_basics`).

## Handles

| Handle | Is |
|---|---|
| `Ty` | a type; made by the builder (`b.i32()`, `b.tensor(&[4, 4], f32)`) |
| `Value` | an SSA value and its type; a mistake makes a *poison* value |
| `Values` | the results of an op (`.one()`, `[i]`, iteration) |
| `Block`, `Op` | a block, an op already built |
| `Loc` | a source location |
| `TypeDef`, `FuncRef` | a definition to apply, a function to call |

All are `Copy` (or cheap to clone) and stay valid for the whole build. `b.types()` returns a
`Types` handle that makes types without borrowing the builder, so
`b.func("f").arg("n", t.index())` works; `Builder` also derefs to it.

## Where ops go

An op is appended to the current block. `b.at(block)`, `b.before(op)` and `b.after(op)` move the
insertion point, `b.in_block(block, |b| …)` moves it and comes back. Regions are closures
(`define`, `if_else`, `for_loop`, `while_loop`, `OpBuilder::with_region`) that restore the place
when they return, and a closure that returns values ends its region (`func.return`, `scf.yield`).
Blocks of a CFG are made first (`b.block(&[ty])`, `b.block_named("loop", &[("i", ty)])`), entered
later, and read with `b.block_arg(block, i)`.

## Mistakes

Nothing panics. A wrong call records a `BuildError` (message, op, and the file and line of the call
through `#[track_caller]`) and returns a poison value; anything built from poison is skipped, so one
mistake is one error. `finish()` returns `Err(BuildErrors)` if there were any, `finish_lenient()`
returns the module anyway. `b.strict(true)` panics at the mistake instead, for tests.

Each call checks what it can know there: operand types and counts, shapes, indices, a call
against its callee (arity, inference of generic parameters), a branch against its target, a yield
against its op, a constant against its type's width. What needs the whole module (terminators,
dominance, unresolved symbols, a dialect's `check` hook) is for the checking passes;
`CheckCx::new` runs the hooks over built IR.

## IR sections of another file

A front end's `#ir` snippet is IR text in the front end's own buffer. `b.ir_section(section, values, types, results, …)`
converts it where the builder is: an `scf.execute_region` with `results`, whose region the converter makes from the
section's tree (`parse_region_cst`), naming `values` (`%a` is the identifier `a`) and `types` (`: T`) as given. Its ops
carry `Loc::Source` of the section's tokens (the buffer registered in the context's `SourceRegistry`), so a message about
one points at the front end's source. `Ty::from_ir` gives a builder type for a type the front end made in the same context.

## Names

Values are named `%0`… per function and blocks `bb0`… per region, so the output parses back.
`b.named("sum")` names the next value, `b.rename(v, "x")` renames one.

## Functions and calls

`b.func("f")` returns a `FuncBuilder`: `arg`, `args`, `returns`, `private`, `nested`, `attr`,
`generic("T", "integer")`, `const_generic("N", index)`, then `define(|b, args| …)` or `declare()`.
Both return a `FuncRef`. `b.call(&f, &args)` checks the call and infers generic parameters from the
arguments; `b.call_with(&f, &[CalleeArg…], &args)` gives them. `b.ret(&values)` is `func.return`.
`b.module_op("module", |b| …)` builds a nested symbol table; a call reaches a symbol through the
nearest table (`@m::@f`).

## Dialects

A dialect is an extension trait on `Builder`; `use` it and call the op.

| Trait | Ops |
|---|---|
| `ArithOps` | constants (`const_int`, `const_float`, `const_bool`, `const_index`, `const_attr`), integer and float arithmetic, `cmpi`/`cmpf`, `select`, casts |
| `CfOps` | `br`, `cond_br`, `switch` |
| `ScfOps` | `if_else`, `if_then`, `for_loop`, `while_loop`, `scf_yield`, `scf_condition` |
| `AffineOps` | `affine_map`, `affine_set`, `affine_apply`, `affine_for`, `affine_if`, `affine_yield` |
| `AsmOps` | `asm_block` |
| `MemrefOps`, `TensorOps` | allocation, load/store, dim, casts; empty, extract, insert, splat, from_elements |
| `AggregateOps` | `struct_make`, `struct_extract`, `struct_insert` |

Any other op is `b.op("d.name").operand(v).result(ty).attr("k", Attr::str("x")).build()`; a dialect
of your own adds a trait the same way (see `dialects.md` for the parser side).

### Control flow

`for_loop(lb, ub, step, &inits, |b, iv, carried| next)` and `if_else(cond, &result_types, then,
otherwise)` take closures that return what they yield. `while_loop(&inits, &result_types, before,
after)`: `before` gets the carried values and returns `(condition, forwarded)`, `after` gets the
forwarded values (typed `result_types`) and returns the next carried values.

### Affine

Maps and sets are made in a closure over an `AffineCx`:

```rust
use dark_lang_dil::builder::prelude::*;

let mut b = Builder::new();
let index = b.index();
b.func("f").arg("n", index).define(|b, a| {
    let map = b.affine_map(1, 1, |e| {          // (d0)[s0] -> (d0 * 2 + s0)
        let (d, s, two) = (e.d(0), e.s(0), e.c(2));
        let twice = e.mul(d, two);
        vec![e.add(twice, s)]
    });
    b.affine_for(0, 10, 2, |b, i| {             // bounds: constants or `index` values
        b.affine_apply(map, &[i], &[a[0]]);
    });
});
```

A product of two dimensions or a divisor that is not a positive constant is reported where the map
is made.

### Assembly

```rust
use dark_lang_dil::builder::{asm::*, prelude::*};

let mut b = Builder::new();
let i64 = b.i64();
b.func("add").arg("a", i64).arg("b", i64).returns(&[i64]).define(|b, a| {
    let block = AsmBlock::new("aarch64").input("x0", a[0]).input("x1", a[1]).output("x0", i64).volatile();
    let sum = b.asm_block(block, |asm| {
        asm.inst("adds", ["x0", "x0", "x1"]);
    });
    sum[0]
});
```

`AsmBlock` takes `input`/`output`, `virtual_input`/`virtual_output` (a class and a `$name`),
`clobbers`, `exact_clobbers`, `volatile`, `pure`, `readonly`. The body has `inst`, `emit(AsmInst)`
(prefixes, predicate, decorators), `label`, `directive`, `directive_commas`, `raw`. Operands are
`reg`, `imm`, `hash_imm`, `label` or an `AsmMemory` (`reg`, `comma_reg`, `disp`, `comma_imm`,
`scaled`, `shift`, `symbol`, `writeback`, `displacement_form`, `of_type`); plain `&str` is a
register. Register and mnemonic names are not checked; a pass that knows the architecture does it.

## Types

`b.i(n)`, `i1`…`i128`, `index`, `f16`/`bf16`/`f32`/`f64`, `vector`, `tensor`, `memref`,
`unranked_tensor`, `unranked_memref`, `complex`, `tuple`, `func_type`, `struct_type`;
`kind(ty)` takes one apart (`TyKind`). Dimensions are integers, `Dim::Dynamic` or a generic
parameter (`Dim`, `VecDim`).

### Type definitions

```rust
use dark_lang_dil::builder::prelude::*;

let mut b = Builder::new();
let i32 = b.i32();
let mut d = b.type_def("list");                  // type.def @list = tuple<!gen.t<0>, @list<!gen.t<0>>>
let t = d.generic("T", "type");
let list = d.define(|b, me| {
    let rest = me.apply(b, &[t.into()]);         // applying itself makes it recursive
    b.tuple(&[t, rest])
});
let ints = list.apply(&mut b, &[i32.into()]);    // @list<i32>
```

A body that applies `me` is recursive and stays a nominal `@list<i32>`, as the parser makes it; any
other definition is replaced by its body with the arguments put in. `apply` checks the argument
count, their kinds and the parameter's trait. A definition has to be written before others use it
(no mutual recursion), and whether a by-value cycle is legal is for a pass.

### Integers of any size

`IntValue` is what `const_int` and `Attr::int` take. It converts from every primitive integer and
from `rug::Integer`, and `IntValue::parse("0xFF…")` reads decimal, hex, binary and octal with `_`
separators. A constant must fit its type read as signed or as unsigned (`-128..=255` for `i8`).

## Attributes

`Attr` is the value of an attribute: `Unit`, `Bool`, `Int`, `TypedInt`, `Float`, `Str`, `Id`,
`Type`, `Symbol`, `List`, `Dict`, `DenseInts`, `DenseFloats`, `SplatInt`, `SplatFloat`,
`AffineMap`, `AffineSet`, with constructors (`Attr::int_of(ty, 3)`, `Attr::str("x")`,
`Attr::dict([…])`). `OpBuilder::attr(key, value)` and `Builder::set_attr(op, key, value)` set one.

## Locations

`loc_file`, `loc_name`, `loc_unknown`, `loc_callsite`, `loc_fused`, `loc_fused_with` make a `Loc`.
`b.with_loc(loc, |b| …)` gives every op built meanwhile that location, `b.set_loc(Some(loc))`
until it is changed, `OpBuilder::loc(loc)` one op, `b.set_op_loc(op, loc)` an op already built.
Ops printed by a dialect write their `loc(…)` after them.

## Limits

- No mutual recursion between type definitions; no check that a recursive aggregate goes through
  an indirection.
- Block-argument names are numbered when the block is made, so they can differ from a parser's
  numbering of the same program.
- `switch` case values, asm immediates and dense element lists are not wider than 128, 128 and 64
  bits.
