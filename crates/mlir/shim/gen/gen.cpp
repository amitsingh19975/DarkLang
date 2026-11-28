// The `gen` dialect (Gen.td), built from what `mlir-tblgen` makes of it, and the C functions the Rust side calls: load the dialect into a
// context, make a `!gen.param<i>`, and read the position of one back.

#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "llvm/ADT/TypeSwitch.h"

#include "GenDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "GenTypes.h.inc"
#define GET_OP_CLASSES
#include "GenOps.h.inc"

using namespace mlir;
using namespace dark::gen;

#include "GenDialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "GenTypes.cpp.inc"
#define GET_OP_CLASSES
#include "GenOps.cpp.inc"

void GenDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "GenTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "GenOps.cpp.inc"
      >();
}

extern "C" {

void dark_mlir_load_gen(MlirContext context) { unwrap(context)->getOrLoadDialect<GenDialect>(); }

MlirType dark_mlir_gen_param(MlirContext context, unsigned index) { return wrap(ParamType::get(unwrap(context), index)); }

// `!gen.struct<[fields], reorder>`: a struct with a type parameter in a field, its fields in declared order.
MlirType dark_mlir_gen_struct(MlirContext context, const MlirType *fields, size_t count, unsigned reorder) {
  SmallVector<Type> types;
  for (size_t i = 0; i < count; ++i)
    types.push_back(unwrap(fields[i]));
  return wrap(StructType::get(unwrap(context), types, reorder));
}

// `!gen.union<[fields]>`: a union with a type parameter in a field.
MlirType dark_mlir_gen_union(MlirContext context, const MlirType *fields, size_t count) {
  SmallVector<Type> types;
  for (size_t i = 0; i < count; ++i)
    types.push_back(unwrap(fields[i]));
  return wrap(UnionType::get(unwrap(context), types));
}

// `!gen.array<length, elem>`: a length `-1 - i` is the value parameter at position i.
MlirType dark_mlir_gen_array(MlirContext context, int64_t length, MlirType elem) {
  return wrap(ArrayType::get(unwrap(context), length, unwrap(elem)));
}

// The length of an `!llvm.array`, or -1 for another type (the C API has no getter for it).
int64_t dark_mlir_llvm_array_length(MlirType type) {
  if (auto a = llvm::dyn_cast<LLVM::LLVMArrayType>(unwrap(type)))
    return static_cast<int64_t>(a.getNumElements());
  return -1;
}

// The position of a `!gen.param<i>`, or -1 for another type.
int dark_mlir_gen_param_index(MlirType type) {
  if (auto param = llvm::dyn_cast<ParamType>(unwrap(type)))
    return static_cast<int>(param.getIndex());
  return -1;
}

}
