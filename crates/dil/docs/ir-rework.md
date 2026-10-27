# IR rework plan: MLIR-style types and ops, generics, converter

Status: PLAN. Steps 1 (types.rs: Type, Dim, GenericVar, subst) and 2 (op.rs/operands.rs/module.rs: Op reshape, AsmOperand, dumper generic form; tests in testing/ir.rs) are BUILT, and step 3 (the converter: `parser/convert/`, aliases, types and attributes, `dense`, generic-form ops, regions, blocks, SSA resolution, locations; `dark --dump-ir`) is BUILT for the generic form; the dialect hook (`IrConverter`/`OpConv`) and symbol resolution (`ir/symbols.rs`, `convert/symbols.rs`, E063/E064/E100) are BUILT too; `type.def`, a real `func` dialect and the verifier are not. Step 2 deviations: `Op.operands` is `Vec<Use{value,span}>`, `OpDetail` is replaced by `sym_name` + `payload` (a function op's `FuncId` is stored in the payload via `Module::set_op_func`), asm operand lists live in `Module::asm_operands` (`AsmOperandsId`), the dumper's `write_function` still prints the old `func.def` form until the func dialect exists. Decisions come from the design discussion
(see the memory notes `ir-generics-design`, `dil-mlir-syntax-direction`).

## 1. Where the IR stands

Already close to MLIR: `Module` (arenas of ops/regions/blocks/values), intrusive op lists, `OpFlags`,
`RegionKind`, `Context` with uniqued `types`/`attrs`/`blobs`, `AttrValue` (now with `Dense`),
`FuncInfo` (has a `GENERIC` flag), `Operand`.

Does not match the new surface language:

| Piece | Problem |
|---|---|
| `Type` | has old-DIL variants (`Unit`, `Bool`, `Never`, `Ptr`, `None`, `Any`, `Opaque`, `Named`); no generic variable, no const parameter, no `type.def` application |
| `Op.ty_sig: Option<TypeSig>` | one flat signature; MLIR ops have operand types and result types that the values already carry |
| `Op.operands: Vec<Operand>` | mixes SSA uses, literals, symbols, asm registers; literals-as-operands do not exist in MLIR (constants are ops) |
| `OpDetail` | closed enum (`None`, `Module`, `Func`); dialect ops need a payload |
| `Value.ty_span`, `Op.ty_sig_span` | span bookkeeping duplicated for types |

## 2. Type model

```text
Type =
  Integer(u32)                      i1, i8, i12, i4096
  Float(FloatKind)
  Index
  Vector { elem, dims: [VecDim] }   fixed or scalable
  Tensor / Memref { elem, dims: [Dim], attrs }
  Complex(elem) / Tuple([..])
  Func(TypeSig)                     (A, B) -> (C)
  Dialect { kind, dialect, payload }          !ns.name<..>
  Generic(GenericVar)               a type parameter  T
  Apply { def: OpId, args: [GenericArg] }   @list<T> when not reducible (recursive type.def)
  Pending, Poison
```

- Dim is `Fixed(u64) | Dynamic | Param(GenericVar)` and VecDim is `Fixed | Scalable | Param`, so `tensor<NxT>` is representable. There is no `ConstParam` type: a value parameter is referenced where it is used (a `Dim::Param`, or `GenericArg::Param`). `GenericArg` is `Type | Const(AttrId) | Param(GenericVar)`.
- `GenericVar { owner: OpId, index: u32 }`: identity is the declaring symbol plus position, so
  there are no manual uids and no accidental capture.
- Removed: `Unit` (empty tuple/`()` function results), `Bool` (is `i1`), `Never` (a region/op
  property, `NORETURN`), `None`, `Any`, `Opaque`, `Named`, `Ptr` (a dialect type `!ptr<T>`).
  `Index` stays abstract (lowered by the `target` preprocessor).
- Substitution `subst(ctx, ty, &Bindings) -> TypeId` is a pure function over interned types, memoized within a call; unchanged types keep their id and the `const` qualifier is kept. The cross-call cache keyed by `(TypeId, bindings)` belongs to the specialization cache (not built). It is the single mechanism for specialization.

## 3. Op model

```text
Op {
  name, dialect, flags,
  operands: [ValueId]            SSA uses only (types live on the Value)
  results:  [ValueId]
  successors: [Successor {block, args: [ValueId]}]
  regions: [RegionId]
  attrs: AttrId                  one dictionary: declared fields + discardable (dotted keys)
  loc, parent, prev, next
  payload: DialectPayload        dialect-owned parsed data (custom-syntax ops)
}
```

- Constants are ops (`arith.constant`), flagged `IS_CONST` (already there); literals disappear from
  `Operand`. `Operand` is kept only for asm bodies (`AsmOperand`), where registers are not SSA.
- `ty_sig`/`ty_sig_span` are removed; the generic form's `: (A,B) -> C` is checked against the
  values' types at conversion.
- `OpDetail` becomes the `payload` plus `FuncInfo` reached through the `func` dialect's
  `payload`; the core knows nothing about functions.
- Properties and attributes merge into `attrs` (decision 10 in the MLIR-shortcomings list).

## 4. Generic symbols

- `FuncInfo` gains `generics: SmallVec<[GenericParam; 2]>` (`name`, `kind: Type | Const(TypeId)`,
  `constraint`). `FuncFlags::GENERIC` becomes `!generics.is_empty()`.
- `type.def` is a symbol-table op: `generics`, `body: TypeId` (may mention itself through `Apply`).
- A specialization is `(SymbolId, Bindings)` -> cloned body with `subst` applied. Cached in a
  `SpecializationCache` keyed by `(SymbolId, interned bindings)` so two callers share one instance.
- Branches on types are a compile-time conditional with a `ty.*` query (like `target.if` for targets; `scf.if` is gone); the pass that resolves it deletes the dead
  arms. The generic body is optimized once with parameters opaque; after substitution only passes
  whose preconditions the bindings unlock re-run.

## 5. Converter (CST -> IR)

Order of work, each step independently testable:

1. **Scaffold:** `convert(ctx, buf, cst) -> Module` walking top-level items; diagnostics reuse the
   CST's tokens for spans.
2. **Aliases:** collect `#a`/`!t`, convert lazily with a memo (cycle = one diagnostic), then replace
   uses; the module never stores aliases. Duplicate aliases are already reported by the CST.
3. **Types and attributes:** every `BuiltinType`/`Type`/`SymbolType`/attr node -> interned id.
   `dense<..> : T` packs through `ir::dense` (splat detection; `dense_resource` keeps the name).
   Affine nodes go through the affine dialect's `elaborate_attr`.
4. **Ops (generic form):** names, operands, results (`%r:2`, `%r#1`), successors, regions, blocks,
   attrs, locations.
5. **Ops (custom form):** each dialect's `IrDialect::convert_op(cst_node)` builds the op; the builtin
   dialect gets `module`.
6. **Symbols:** per symbol-table op, a name -> op map; `@a::@b` resolution; E063/E064 with "first
   defined here".
7. **Asm blocks:** `AsmBody` -> `AsmOperand`s, arch-table validation, clobber inference.

## 6. Build order and risk

| Step | What | Risk / notes |
|---|---|---|
| 1 | New `Type`, `Dim`, `GenericVar`, `subst`; dumper updated; old variants removed | touches `dumper.rs`, `module.rs`, `context.rs`; `vm/` and `parser_v2/` are dead code, left alone |
| 2 | `Op` reshaped (operands as `ValueId`, successors, payload); `Operand` -> `AsmOperand` | the biggest diff; no producers exist yet, so only the dumper and `module.rs` change |
| 3 | Converter steps 1-4 | first end-to-end test: parse -> convert -> dump -> reparse equals |
| 4 | Symbols, `func.func` + `type.def` dialects with generic headers | needs the generic header in `FuncInfo` |
| 5 | `scf.yield`, a `ty.*` conditional, const-condition folder, specialization | needs the pass framework hooks (not yet in the new parser tree) |
| 6 | Asm conversion, verifier | last |

Round-trip is the main correctness check: dump(convert(src)) must reparse to the same IR.

## 7. Open questions

- Trait constraints: fixed builtin set or user-defined from `ty.*` predicates.
- `where` shorthand for function-local aliases (deferred).
- Whether `Index` width is chosen by a `target` preprocessor pass or at conversion.
- Do dialect types keep `payload: u64` (opaque) or move to a typed side store like affine's.

## 8. Parallel front end

`parse_cst` and `convert` take a fast path on large files (`cst::parallel`, `convert::parallel`,
all on one [rayon] pool through `parser::par`). Both are speculative: they report to a consumer
that discards, check themselves, and return `None` for the sequential code to redo, so a file
with any diagnostic reports in source order exactly as before.

- **Parse:** top-level items are cut at line starts outside every bracket and parsed as chunks.
  Used only if every chunk parsed clean, ended exactly on its boundary, and saw the aliases the
  sequential parse would have (the aliases are found by a pre-scan and verified afterwards). The
  joined tree equals the sequential one node for node.
- **Convert:** what items share is done once (aliases, `type.def`s completed ahead of use, ids for
  ops that own generic parameters, made up front like `type.def` placeholders). Each group of
  items then converts into a fork of the module (`Module::fork`), and the forks are joined in
  item order (`ir::merge`: counts give the id shifts, shifting runs in parallel, appending is
  sequential). The joined module equals the sequential one id for id. Declined (sequential):
  locations, `type.def` inside a `module`, a top-level SSA name defined twice or used across
  groups, and anything that reports.
- **Contention** was the cost, not the work: every thread interning the same few names, types and
  dialects fought over one lock word or reference count. Each thread keeps recent ids (strings,
  types, attributes, dialect lookups) and its own copy of the dialect objects.
- `tests`: `testing/parallel.rs` compares text, diagnostics and every arena id with the sequential
  result, and checks the fast path really ran.
- **Lex:** the source is cut at line starts that follow a line closing something at the left edge
  and begin an item (`lexer::parallel`), each chunk is lexed into a buffer with a store of its
  own, and the buffers are joined: tokens are copied into place in parallel with their value ids
  and bracket links renumbered, and the chunks' stores are absorbed into the real one in file
  order (`SharedValueStores::absorb`), which gives every value the id one thread would have given.
  Declined (sequential) when a chunk reports anything, does not end where the next starts with
  its brackets closed (a comment or string across a cut), or the token count does not fit.
- **After conversion:** the dialects' checks (`func.call` against its callee, `scf.yield` against
  its op) run through `FinishCx::par_check`: they get a read-only `CheckCx`, run on slices of the
  dialect's ops on several threads, and what they find is reported afterwards in op order, so the
  diagnostics are the same as with one thread. Symbol tables find each definition's table, and
  references resolve, on several threads too (`SymbolTables::build` / `resolve_all`).
- **Module bodies:** a top-level `module` big enough is converted as far as its op (name,
  attributes, empty body) ahead of the workers (`Converter::shell_regions`, `Deferred`); its body
  ops are then items like any other, converted into the module's block, in that block's scope
  (isolated from above). The module is made before the ops in it, so ids differ from a sequential
  conversion of such a file; everything printed is the same.
- **Module bodies, lex and parse:** the lexer does not care what is open at a cut: brackets left
  open at the end of a chunk and closers with nothing open are linked when the chunks are joined
  (kinds must pair, nothing may be left over). The parser skips chunks: a big top-level `module`'s
  body is cut into statement chunks like the file into item chunks, one ordinary pass parses what is
  left (file start and end, the module's header and brace) leaving `Splice` events, chunks parse on
  their own at the nesting depth the pass had there, and the tree builder puts their trees in
  (`builder::build_with`): the builder only counts where each chunk falls, and the finished arrays are then filled in parallel, each chunk shifting its own ids as it is written. A chunk that does not parse
  clean, or a splice the pass never reached (the module is shaped differently than assumed),
  sends the file to the sequential parser.
- **Memory:** the front end allocates and frees whole arrays phase by phase (a chunk's tokens
  and tree are copied into one array and freed), so what an allocator keeps for reuse adds to the
  peak of the next phase. The CLI therefore sends allocations of 256 KB and up straight to the
  system, which returns them to the OS on free, and keeps mimalloc for the small ones. Chunks'
  trees and tokens are freed as each is copied. A node of the tree is 24 bytes (an op's details
  are in `Cst::ops`, not in the node); for the 85 MB test file the peak went 4.0 GB → 3.3 GB, and
  most of what is left is the three structures alive together while converting (tokens, tree, IR).

## 9. Building IR from code

Reference: `src/doc/builder.md` (rustdoc: `dark_lang_dil::doc::builder`); examples: `crates/dil/examples/`.

`dil::builder` (`Builder`, `prelude`) makes a module the way the converter does, so everything that
reads parsed IR reads built IR, and what is built prints as source that parses back to the same
text (`testing/builder_api.rs` checks each dialect against the parser's output).

- **Handles, not references:** `Ty`, `Value` (remembers its type), `Block`, `Op` are `Copy`. A
  `Types` handle (`b.types()`) makes types without borrowing the builder, so
  `b.func("f").arg("n", t.index())` works.
- **Where ops go:** the end of the current block (`b.at(block)`, `before`, `after`); regions are
  closures (`define`, `if_else`, `for_loop`, `OpBuilder::region`) that restore the place when they
  return. Blocks of a CFG are made first (`b.block(&[ty])`) and entered later. A closure that
  returns values ends its region (`func.return`, `scf.yield`).
- **Mistakes are collected, not panicked** (`strict(true)` panics): the call records a
  `BuildError` with the caller's file and line (`#[track_caller]`) and returns a poison value;
  anything built from poison is skipped, so a mistake is one error.
- **Each call checks what it can know:** operand types and counts, shapes and indices, calls
  against their callee (arity, inference of generic parameters), branches against their target,
  yields against their op. What needs the whole module (terminators, dominance, unresolved
  symbols, a dialect's `check` hook over its ops) is for the checking passes; `CheckCx::new` lets a
  pass run the hooks over built IR.
- **Names** are made (`%0`… per function, `bb0`… per region) so the output parses back;
  `b.named("x")` names the next value.
- **Dialects are traits** (`ArithOps`, `CfOps`, `ScfOps` (incl. `while_loop`), `AffineOps`,
  `AsmOps`, `MemrefOps`, `TensorOps`, `AggregateOps`; functions and calls are on `Builder`); `b.op("d.name")` builds any op; a dialect
  of your own adds a trait the same way.
- **Integers of any size:** `IntValue` (from any primitive int, a `rug::Integer`, or
  `IntValue::parse("0xFF…")`) is what `const_int` and `Attr::int` take; a constant must fit its
  type read as signed or as unsigned (`-128..=255` for `i8`).
- **Type definitions:** `b.type_def("list")` (then `generic`, `const_generic`) and
  `define(|b, me| body)` make a `type.def`; `def.apply(&mut b, &[CalleeArg…])` uses it. A body that
  applies `me` is recursive and stays a nominal `@list<i32>`, as the parser makes it; any other
  definition is replaced by its body with the arguments put in. A definition has to be written
  before others use it (no mutual recursion), and whether a by-value cycle is legal is for a pass.
- **Affine:** maps and sets are made in a closure over an `AffineCx` (`e.d(0)`, `e.s(0)`, `e.mul`,
  …; non-affine products and bad divisors are reported where the map is made); `affine_apply`
  and `affine_for` (constant or `index` bounds) use them.
- **Asm:** an `AsmBlock` (arch, `input`/`output` registers, clobbers, `volatile`…) and a body
  closure (`inst`, `emit(AsmInst)`, `label`, `directive`, `raw`; operands `reg`, `imm`,
  `AsmMemory`). Register and mnemonic names are not checked here; a pass that knows the
  architecture does that.
- **Locations:** `loc_file/name/unknown/callsite/fused` make a `Loc`; `with_loc(loc, …)` /
  `set_loc` put it on every op built meanwhile, `OpBuilder::loc` on one op. Ops printed by a
  dialect now write their `loc(…)` too.
