// The `gen` dialect (Gen.td), built from what `mlir-tblgen` makes of it, and the C functions the Rust side calls: load the dialect into a
// context, make a `!gen.param<i>`, and read the position of one back.

#include "mlir/CAPI/IR.h"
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

// The position of a `!gen.param<i>`, or -1 for another type.
int dark_mlir_gen_param_index(MlirType type) {
  if (auto param = llvm::dyn_cast<ParamType>(unwrap(type)))
    return static_cast<int>(param.getIndex());
  return -1;
}

}
