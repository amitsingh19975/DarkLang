//===- Gen.td - the `gen` dialect: operations on a type parameter ---------===//
//
// The MLIR side of DIL's `gen` dialect (crates/dil/src/doc/generics.md, stage 3). A generic function keeps its type parameters as
// `!gen.param<i>` (position i of the function's header), and what its body does to them as `gen` ops; MLIR's own passes run on that once,
// and `gen-specialize` (stage 4) makes the instances before `convert-to-llvm`.
//
//===----------------------------------------------------------------------===//

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypeInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

def Gen_Dialect : Dialect {
  let name = "gen";
  let cppNamespace = "::dark::gen";
  let summary = "Operations on values of a generic type parameter";
  let useDefaultTypePrinterParser = 1;
}

// A type parameter: its position in the header of the generic function it is used in. It can be the element of a memref or a vector.
def Gen_ParamType : TypeDef<Gen_Dialect, "Param", [MemRefElementTypeInterface, VectorElementTypeInterface]> {
  let mnemonic = "param";
  let summary = "a type parameter, by its position in the function's header";
  let parameters = (ins "unsigned":$index);
  let assemblyFormat = "`<` $index `>`";
}

// A struct with a type parameter in a field: `!gen.struct<[!gen.param<0>, i8], 1>` (the fields in the order they are declared, then DIL's
// layout flags: 0 for C's order, 1 `reorder`, 2 `packed`, 3 both). `gen-specialize` makes it what DIL makes it for the instance's types: an
// `!llvm.struct` in DIL's order, or a packed struct's integer.
def Gen_StructType : TypeDef<Gen_Dialect, "Struct"> {
  let mnemonic = "struct";
  let summary = "a struct with a type parameter in a field";
  let parameters = (ins ArrayRefParameter<"Type">:$fields, "unsigned":$layout);
  let assemblyFormat = "`<` `[` $fields `]` `,` $layout `>`";
}

// An array with a type parameter as its element or a value parameter as its length: `!gen.array<-2, !gen.param<0>>` (a length `-1 - i` is
// the value parameter at position i). `gen-specialize` makes it an `!llvm.array`.
def Gen_ArrayType : TypeDef<Gen_Dialect, "Array"> {
  let mnemonic = "array";
  let summary = "an array with a parameter in it";
  let parameters = (ins "int64_t":$length, "Type":$elementType);
  let assemblyFormat = "`<` $length `,` $elementType `>`";
}

class Gen_Op<string mnemonic, list<Trait> traits = []> : Op<Gen_Dialect, mnemonic, traits>;

// `%s = gen.undef : !gen.struct<…>`, `%t = gen.insertvalue %s[0], %v : !gen.struct<…>, T`, `%v = gen.extractvalue %s[0] : !gen.struct<…> -> T`:
// `llvm.mlir.undef`, `llvm.insertvalue` and `llvm.extractvalue` of a struct or array with a parameter in it, by the position a field is
// declared at; `gen-specialize` makes them those ops, at the position the instance's layout gives (an `index` field is held as an `i64`).
def Gen_UndefOp : Gen_Op<"undef", [Pure]> {
  let results = (outs AnyType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

def Gen_InsertValueOp : Gen_Op<"insertvalue", [Pure, AllTypesMatch<["container", "result"]>]> {
  let arguments = (ins AnyType:$container, AnyType:$value, I64Attr:$position);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$container `[` $position `]` `,` $value attr-dict `:` type($container) `,` type($value)";
}

def Gen_ExtractValueOp : Gen_Op<"extractvalue", [Pure]> {
  let arguments = (ins AnyType:$container, I64Attr:$position);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$container `[` $position `]` attr-dict `:` type($container) `->` type($result)";
}

// `%r = "gen.op"(%a, %b) {deferred = "llvm.load", …}`: an op MLIR does not take on a parameter's type as it is (DIL's `defer_for_mlir` says
// which), deferred: `gen-specialize` builds the op `deferred` names once the types are concrete, with these operands, results, the other
// attributes and the regions, so MLIR checks it then.
def Gen_DeferredOp : Gen_Op<"op"> {
  let arguments = (ins StrAttr:$deferred, Variadic<AnyType>:$args);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region VariadicRegion<AnyRegion>:$bodies);
}

// `%n = gen.value 1 : index`: the value of the value parameter at a position (`#gen.v<1>`), as the size of a memref the body makes. An
// instance has the number there, or the size of the argument the parameter came from when that size is not known.
def Gen_ValueOp : Gen_Op<"value", [Pure]> {
  let arguments = (ins I64Attr:$index);
  let results = (outs Index:$result);
  let assemblyFormat = "$index attr-dict `:` type($result)";
}

// `%r = gen.<op> %a, %b : T`
class Gen_Binary<string mnemonic, list<Trait> traits = []>
    : Gen_Op<mnemonic, !listconcat(traits, [SameOperandsAndResultType])> {
  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
}

def Gen_AddOp : Gen_Binary<"add", [Pure, Commutative]>;
def Gen_SubOp : Gen_Binary<"sub", [Pure]>;
def Gen_MulOp : Gen_Binary<"mul", [Pure, Commutative]>;
// a division or remainder by zero traps for an integer: not pure
def Gen_DivOp : Gen_Binary<"div">;
def Gen_RemOp : Gen_Binary<"rem">;
def Gen_AndOp : Gen_Binary<"and", [Pure, Commutative]>;
def Gen_OrOp  : Gen_Binary<"or", [Pure, Commutative]>;
def Gen_XorOp : Gen_Binary<"xor", [Pure, Commutative]>;
def Gen_ShlOp : Gen_Binary<"shl", [Pure]>;
def Gen_ShrOp : Gen_Binary<"shr", [Pure]>;

// `%c = gen.<op> %a, %b : T -> i1` (or a shaped i1)
class Gen_Compare<string mnemonic>
    : Gen_Op<mnemonic, [Pure, SameTypeOperands]> {
  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `->` type($result)";
}

def Gen_EqOp : Gen_Compare<"eq">;
def Gen_NeOp : Gen_Compare<"ne">;
def Gen_LtOp : Gen_Compare<"lt">;
def Gen_LeOp : Gen_Compare<"le">;
def Gen_GtOp : Gen_Compare<"gt">;
def Gen_GeOp : Gen_Compare<"ge">;

// `%n = gen.neg %a : T`
def Gen_NegOp : Gen_Op<"neg", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins AnyType:$operand);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$operand attr-dict `:` type($result)";
}

// `%z = gen.zero : T`
class Gen_Constant<string mnemonic> : Gen_Op<mnemonic, [Pure]> {
  let results = (outs AnyType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

def Gen_ZeroOp : Gen_Constant<"zero">;
def Gen_OneOp  : Gen_Constant<"one">;

// `%r = gen.call @f(%a, %b) : (i32, i32) -> i32`: a call of a generic function that is not instantiated yet (MLIR's `func.call` checks its
// types against the callee's parameters); `gen-specialize` makes it a `func.call` of the instance.
def Gen_CallOp : Gen_Op<"call"> {
  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<AnyType>:$args);
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = "$callee `(` $args `)` attr-dict `:` functional-type($args, $results)";
}

// `gen.drop %a : T`: the value is done with. `gen-specialize` gives it the function the instance's call names for `T`
// (`fn`), and it is that call, or nothing. Not `Pure`: it is never removed as unused.
def Gen_DropOp : Gen_Op<"drop"> {
  let arguments = (ins Variadic<AnyType>:$operands);
  let assemblyFormat = "$operands attr-dict `:` type($operands)";
}

// `%w = gen.cast %a : T to U`; `{unsigned}` (a discardable unit attribute) makes its integer side unsigned
def Gen_CastOp : Gen_Op<"cast", [Pure]> {
  let arguments = (ins AnyType:$operand);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$operand attr-dict `:` type($operand) `to` type($result)";
}

// `%sz = gen.sizeof : !gen.param<0>` — byte size of `$target_type` as `index`, lowered on specialization.
def Gen_SizeOfOp : Gen_Op<"sizeof", [Pure]> {
  let arguments = (ins TypeAttr:$target_type);
  let results = (outs Index:$result);
  let assemblyFormat = "attr-dict `:` $target_type";
}

// `%al = gen.alignof : !gen.param<0>` — byte alignment of `$target_type` as `index`, lowered on specialization.
def Gen_AlignOfOp : Gen_Op<"alignof", [Pure]> {
  let arguments = (ins TypeAttr:$target_type);
  let results = (outs Index:$result);
  let assemblyFormat = "attr-dict `:` $target_type";
}
