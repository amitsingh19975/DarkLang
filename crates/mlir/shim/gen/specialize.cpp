// `gen-specialize` (crates/dil/src/doc/generics.md, stage 4): the MLIR side of `specialize`. A generic function (a `func.func` with a
// `generics` attribute) has its type parameters as `!gen.param<i>` and what it does to them as `gen` ops. For each call of one with concrete
// types this makes an instance: a copy with every `!gen.param<i>` replaced by the type the call binds, and its `gen` ops rewritten to the
// `arith` ops they mean (the same table as DIL's `generic::meaning`). Calls inside an instance are specialized in turn; one instance serves
// every call with the same types. The generic functions are removed at the end, so what reaches `convert-to-llvm` is plain code.
//
// A value parameter used as a dimension of the signature is `?` in MLIR's types (they have no other way to write it), and the function's
// `gen.dims` says which: four numbers each, (0 for an input or 1 for a result, its position, the dimension, the parameter). A call binds it
// to the size its own type has there, and the instance's signature has that size: its body still sees `?`, through a cast at the entry
// and before each return, which canonicalization folds into what uses it.

#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <cstring>
#include <optional>
#include <string>

#include "GenDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "GenTypes.h.inc"
#define GET_OP_CLASSES
#include "GenOps.h.inc"

using namespace mlir;
using namespace dark::gen;

namespace {

bool isGeneric(func::FuncOp f) { return f->hasAttr("generics"); }

// Matches `pattern` (which may mention parameters) against the concrete `actual`, recording what each type parameter must be (`bound`) and
// each value parameter a `!gen.vector` has as a size (`values`).
bool unify(Type pattern, Type actual, SmallVectorImpl<Type> &bound, SmallVectorImpl<std::optional<int64_t>> &values) {
  if (auto p = llvm::dyn_cast<ParamType>(pattern)) {
    unsigned i = p.getIndex();
    if (bound.size() <= i)
      bound.resize(i + 1);
    if (!bound[i]) {
      bound[i] = actual;
      return true;
    }
    return bound[i] == actual;
  }
  if (pattern == actual)
    return true;
  if (auto pl = llvm::dyn_cast<LanesType>(pattern)) {
    auto av = llvm::dyn_cast<VectorType>(actual);
    if (!av || av.isScalable() || av.getRank() != static_cast<int64_t>(pl.getShape().size()))
      return false;
    for (auto [size, actualSize] : llvm::zip(pl.getShape(), av.getShape())) {
      if (size >= 0) {
        if (size != actualSize)
          return false;
        continue;
      }
      unsigned i = static_cast<unsigned>(-1 - size);
      if (values.size() <= i)
        values.resize(i + 1);
      if (values[i] && *values[i] != actualSize)
        return false;
      values[i] = actualSize;
    }
    return unify(pl.getElementType(), av.getElementType(), bound, values);
  }
  if (auto pv = llvm::dyn_cast<VectorType>(pattern)) {
    auto av = llvm::dyn_cast<VectorType>(actual);
    return av && pv.getShape() == av.getShape() && pv.getScalableDims() == av.getScalableDims() &&
           unify(pv.getElementType(), av.getElementType(), bound, values);
  }
  if (auto pm = llvm::dyn_cast<MemRefType>(pattern)) {
    auto am = llvm::dyn_cast<MemRefType>(actual);
    return am && pm.getShape() == am.getShape() && pm.getLayout() == am.getLayout() &&
           pm.getMemorySpace() == am.getMemorySpace() && unify(pm.getElementType(), am.getElementType(), bound, values);
  }
  if (auto pt = llvm::dyn_cast<RankedTensorType>(pattern)) {
    auto at = llvm::dyn_cast<RankedTensorType>(actual);
    return at && pt.getShape() == at.getShape() && unify(pt.getElementType(), at.getElementType(), bound, values);
  }
  return false;
}

bool mentionsParam(Type type) {
  bool found = false;
  type.walk([&](Type t) {
    if (llvm::isa<ParamType>(t))
      found = true;
  });
  return found;
}

// `gen.dims` of a function: (input or result, position, dimension, parameter) per value parameter used as a dimension of its signature.
struct DimSite {
  bool result;
  unsigned position, dim, param;
};

SmallVector<DimSite> dimSites(func::FuncOp f) {
  SmallVector<DimSite> sites;
  auto dims = f->getAttrOfType<DenseI64ArrayAttr>("gen.dims");
  if (!dims)
    return sites;
  ArrayRef<int64_t> v = dims.asArrayRef();
  for (size_t i = 0; i + 3 < v.size(); i += 4)
    sites.push_back({v[i] == 1, static_cast<unsigned>(v[i + 1]), static_cast<unsigned>(v[i + 2]), static_cast<unsigned>(v[i + 3])});
  return sites;
}

// `type` (a ranked memref or tensor) with dimension `dim` of size `size`; null for any other type.
Type withDim(Type type, unsigned dim, int64_t size) {
  auto shaped = llvm::dyn_cast<ShapedType>(type);
  if (!shaped || !shaped.hasRank() || dim >= shaped.getRank() || !llvm::isa<MemRefType, RankedTensorType>(type))
    return {};
  SmallVector<int64_t> shape(shaped.getShape());
  shape[dim] = size;
  return shaped.cloneWith(shape, shaped.getElementType());
}

// The instance's name: the function's, then each parameter's type or size (`?` for a dynamic one), as DIL names its instances.
std::string mangled(func::FuncOp callee, ArrayRef<Type> bound, ArrayRef<std::optional<int64_t>> values) {
  std::string name = callee.getName().str();
  size_t n = std::max(bound.size(), values.size());
  for (size_t i = 0; i < n; ++i) {
    std::string text;
    if (i < values.size() && values[i]) {
      text = ShapedType::isDynamic(*values[i]) ? "_" : std::to_string(*values[i]);
    } else if (i < bound.size() && bound[i]) {
      llvm::raw_string_ostream os(text);
      bound[i].print(os);
      os.flush();
    }
    name += '$';
    for (char c : text)
      name += (std::isalnum(static_cast<unsigned char>(c)) || c == '_') ? c : '_';
  }
  return name;
}

// Gives an instance the sizes its value parameters were bound to: its signature has them, and its body, written for `?`, gets the
// arguments through a cast and gives its results through one.
void applySizes(func::FuncOp instance, ArrayRef<DimSite> sites, ArrayRef<std::optional<int64_t>> values) {
  FunctionType sig = instance.getFunctionType();
  SmallVector<Type> inputs(sig.getInputs()), results(sig.getResults());
  for (const DimSite &site : sites) {
    if (site.param >= values.size() || !values[site.param] || ShapedType::isDynamic(*values[site.param]))
      continue;
    Type &slot = site.result ? results[site.position] : inputs[site.position];
    if (Type sized = withDim(slot, site.dim, *values[site.param]))
      slot = sized;
  }
  auto cast = [](OpBuilder &b, Location loc, Value v, Type to) -> Value {
    if (llvm::isa<MemRefType>(to))
      return memref::CastOp::create(b, loc, to, v).getResult();
    return tensor::CastOp::create(b, loc, to, v).getResult();
  };
  if (!instance.isExternal()) {
    Block &entry = instance.getBody().front();
    OpBuilder b(&entry, entry.begin());
    for (unsigned i = 0; i < inputs.size(); ++i) {
      BlockArgument arg = entry.getArgument(i);
      Type written = arg.getType();
      if (written == inputs[i])
        continue;
      arg.setType(inputs[i]);
      Value seen = cast(b, instance.getLoc(), arg, written);
      arg.replaceAllUsesExcept(seen, seen.getDefiningOp());
    }
    instance.walk([&](func::ReturnOp ret) {
      OpBuilder rb(ret);
      for (unsigned i = 0; i < ret.getNumOperands() && i < results.size(); ++i)
        if (ret.getOperand(i).getType() != results[i])
          ret->setOperand(i, cast(rb, ret.getLoc(), ret.getOperand(i), results[i]));
    });
  }
  instance.setFunctionType(FunctionType::get(instance.getContext(), inputs, results));
  instance->removeAttr("gen.dims");
}

enum class Kind { Int, Float, Other };

Kind kindOf(Type type) {
  Type elem = getElementTypeOrSelf(type);
  if (llvm::isa<IntegerType, IndexType>(elem))
    return Kind::Int;
  if (llvm::isa<FloatType>(elem))
    return Kind::Float;
  return Kind::Other;
}

unsigned widthOf(Type type) {
  Type elem = getElementTypeOrSelf(type);
  if (auto i = llvm::dyn_cast<IntegerType>(elem))
    return i.getWidth();
  if (auto f = llvm::dyn_cast<FloatType>(elem))
    return f.getWidth();
  return 0;
}

// The value `gen.cast` from `from`'s type to `to` is.
FailureOr<Value> castTo(OpBuilder &b, Location loc, Value from, Type to) {
  Type ft = from.getType();
  if (ft == to)
    return from;
  Kind fk = kindOf(ft), tk = kindOf(to);
  bool findex = llvm::isa<IndexType>(getElementTypeOrSelf(ft)), tindex = llvm::isa<IndexType>(getElementTypeOrSelf(to));
  if (fk == Kind::Int && tk == Kind::Int && (findex || tindex))
    return arith::IndexCastOp::create(b, loc, to, from).getResult();
  unsigned fw = widthOf(ft), tw = widthOf(to);
  if (fk == Kind::Int && tk == Kind::Float)
    return arith::SIToFPOp::create(b, loc, to, from).getResult();
  if (fk == Kind::Float && tk == Kind::Int)
    return arith::FPToSIOp::create(b, loc, to, from).getResult();
  if (fk == Kind::Int && tk == Kind::Int)
    return fw < tw ? arith::ExtSIOp::create(b, loc, to, from).getResult() : arith::TruncIOp::create(b, loc, to, from).getResult();
  if (fk == Kind::Float && tk == Kind::Float)
    return fw < tw ? arith::ExtFOp::create(b, loc, to, from).getResult() : arith::TruncFOp::create(b, loc, to, from).getResult();
  return failure();
}

// The value a `gen` op is for its now concrete types, built before it.
FailureOr<Value> meaning(OpBuilder &b, Operation *op) {
  Location loc = op->getLoc();
  StringRef name = op->getName().stripDialect();
  Type ty = op->getNumOperands() ? op->getOperand(0).getType() : op->getResult(0).getType();
  Kind k = kindOf(ty);
  if (k == Kind::Other)
    return failure();
  bool i = k == Kind::Int;
  auto lhs = [&] { return op->getOperand(0); };
  auto rhs = [&] { return op->getOperand(1); };
  if (name == "add")
    return i ? arith::AddIOp::create(b, loc, lhs(), rhs()).getResult() : arith::AddFOp::create(b, loc, lhs(), rhs()).getResult();
  if (name == "sub")
    return i ? arith::SubIOp::create(b, loc, lhs(), rhs()).getResult() : arith::SubFOp::create(b, loc, lhs(), rhs()).getResult();
  if (name == "mul")
    return i ? arith::MulIOp::create(b, loc, lhs(), rhs()).getResult() : arith::MulFOp::create(b, loc, lhs(), rhs()).getResult();
  if (name == "div")
    return i ? arith::DivSIOp::create(b, loc, lhs(), rhs()).getResult() : arith::DivFOp::create(b, loc, lhs(), rhs()).getResult();
  if (name == "rem")
    return i ? arith::RemSIOp::create(b, loc, lhs(), rhs()).getResult() : arith::RemFOp::create(b, loc, lhs(), rhs()).getResult();
  if (i && name == "and")
    return arith::AndIOp::create(b, loc, lhs(), rhs()).getResult();
  if (i && name == "or")
    return arith::OrIOp::create(b, loc, lhs(), rhs()).getResult();
  if (i && name == "xor")
    return arith::XOrIOp::create(b, loc, lhs(), rhs()).getResult();
  if (i && name == "shl")
    return arith::ShLIOp::create(b, loc, lhs(), rhs()).getResult();
  if (i && name == "shr")
    return arith::ShRSIOp::create(b, loc, lhs(), rhs()).getResult();
  if (name == "neg") {
    if (!i)
      return arith::NegFOp::create(b, loc, lhs()).getResult();
    Value zero = arith::ConstantOp::create(b, loc, llvm::cast<TypedAttr>(b.getZeroAttr(ty))).getResult();
    return arith::SubIOp::create(b, loc, zero, lhs()).getResult();
  }
  if (name == "zero")
    return arith::ConstantOp::create(b, loc, llvm::cast<TypedAttr>(b.getZeroAttr(ty))).getResult();
  if (name == "one")
    return arith::ConstantOp::create(b, loc, llvm::cast<TypedAttr>(b.getOneAttr(ty))).getResult();
  if (name == "cast")
    return castTo(b, loc, lhs(), op->getResult(0).getType());
  struct Cmp {
    const char *name;
    arith::CmpIPredicate ip;
    arith::CmpFPredicate fp;
  };
  static const Cmp cmps[] = {
      {"eq", arith::CmpIPredicate::eq, arith::CmpFPredicate::OEQ},
      {"ne", arith::CmpIPredicate::ne, arith::CmpFPredicate::UNE},
      {"lt", arith::CmpIPredicate::slt, arith::CmpFPredicate::OLT},
      {"le", arith::CmpIPredicate::sle, arith::CmpFPredicate::OLE},
      {"gt", arith::CmpIPredicate::sgt, arith::CmpFPredicate::OGT},
      {"ge", arith::CmpIPredicate::sge, arith::CmpFPredicate::OGE},
  };
  for (const Cmp &c : cmps)
    if (name == c.name)
      return i ? arith::CmpIOp::create(b, loc, c.ip, lhs(), rhs()).getResult()
               : arith::CmpFOp::create(b, loc, c.fp, lhs(), rhs()).getResult();
  return failure();
}

// Rewrites the `gen` ops under `root` to the ops they mean; the name of the first that has none.
LogicalResult lower(Operation *root, std::string &error) {
  SmallVector<Operation *> ops;
  // (a `gen.call` is answered by the specialization itself)
  root->walk([&](Operation *op) {
    if (op->getDialect() && op->getDialect()->getNamespace() == "gen" && !llvm::isa<CallOp, ValueOp>(op))
      ops.push_back(op);
  });
  for (Operation *op : ops) {
    OpBuilder b(op);
    FailureOr<Value> value = meaning(b, op);
    if (failed(value)) {
      std::string type;
      llvm::raw_string_ostream os(type);
      (op->getNumOperands() ? op->getOperand(0).getType() : op->getResult(0).getType()).print(os);
      os.flush();
      error = op->getName().getStringRef().str() + " has no meaning for " + type;
      return failure();
    }
    op->getResult(0).replaceAllUsesWith(*value);
    op->erase();
  }
  return success();
}

// Each `gen.value i` of an instance: the size parameter i was bound to, or, when that is not known (`?`), the size of the argument it came
// from.
LogicalResult lowerValues(func::FuncOp instance, ArrayRef<DimSite> sites, ArrayRef<std::optional<int64_t>> values, std::string &error) {
  SmallVector<ValueOp> ops;
  instance.walk([&](ValueOp op) { ops.push_back(op); });
  for (ValueOp op : ops) {
    uint64_t i = op.getIndex();
    OpBuilder b(op);
    Value value;
    if (i < values.size() && values[i] && !ShapedType::isDynamic(*values[i])) {
      value = arith::ConstantIndexOp::create(b, op.getLoc(), *values[i]).getResult();
    } else {
      const DimSite *site = llvm::find_if(sites, [&](const DimSite &s) { return !s.result && s.param == i; });
      if (site == sites.end() || instance.isExternal()) {
        error = "the size of value parameter " + std::to_string(i) + " is known neither at the call nor from an argument";
        return failure();
      }
      // (a size that is not known left the argument as the caller passed it: `applySizes` cast none)
      BlockArgument arg = instance.getBody().front().getArgument(site->position);
      if (llvm::isa<MemRefType>(arg.getType()))
        value = memref::DimOp::create(b, op.getLoc(), arg, site->dim).getResult();
      else
        value = tensor::DimOp::create(b, op.getLoc(), arg, site->dim).getResult();
    }
    op.getResult().replaceAllUsesWith(value);
    op.erase();
  }
  return success();
}

} // namespace

extern "C" {

// Specializes the generic functions of `module` for their calls and removes them. The number of instances made, or -1 with the reason in
// `error` (at most `capacity` bytes, ended by a zero).
int dark_mlir_gen_specialize(MlirOperation module, char *error, size_t capacity) {
  auto top = llvm::dyn_cast<ModuleOp>(unwrap(module));
  auto fail = [&](const std::string &why) {
    if (capacity) {
      size_t n = std::min(why.size(), capacity - 1);
      std::memcpy(error, why.data(), n);
      error[n] = 0;
    }
    return -1;
  };
  if (!top)
    return fail("not a module");
  SymbolTable symbols(top);
  SmallVector<func::FuncOp> generics;
  for (auto f : top.getOps<func::FuncOp>())
    if (isGeneric(f))
      generics.push_back(f);
  // a `gen` op written on a concrete type (`gen.mul : i64`) is the op it means there, as an instance's are
  for (auto f : top.getOps<func::FuncOp>()) {
    std::string why;
    if (!isGeneric(f) && failed(lower(f, why)))
      return fail(why);
  }
  if (generics.empty())
    return 0;

  // the calls to answer: those outside generic functions first, then those of each instance made
  SmallVector<CallOp> work;
  auto collect = [&](Operation *root) { root->walk([&](CallOp call) { work.push_back(call); }); };
  for (auto f : top.getOps<func::FuncOp>())
    if (!isGeneric(f))
      collect(f);

  llvm::DenseMap<std::pair<Operation *, Attribute>, func::FuncOp> made;
  int instances = 0;
  while (!work.empty()) {
    CallOp call = work.pop_back_val();
    auto callee = symbols.lookup<func::FuncOp>(call.getCallee());
    if (!callee)
      return fail("gen.call of @" + call.getCallee().str() + ", which is no function here");
    FunctionType sig = callee.getFunctionType();
    bool ok = sig.getNumInputs() == call.getArgs().size() && sig.getNumResults() == call->getNumResults();
    if (!ok)
      return fail("the call of @" + callee.getName().str() + " does not give each of its type parameters one concrete type");
    // the value parameters first: each takes the size the call's type has where the signature has it; the signature, with those sizes,
    // is then matched for the type parameters
    SmallVector<Type> inputs(sig.getInputs()), results(sig.getResults());
    SmallVector<std::optional<int64_t>> values;
    SmallVector<DimSite> sites = dimSites(callee);
    for (const DimSite &site : sites) {
      Type actual = site.result ? call->getResult(site.position).getType() : call.getArgs()[site.position].getType();
      auto shaped = llvm::dyn_cast<ShapedType>(actual);
      if (!shaped || !shaped.hasRank() || site.dim >= shaped.getRank())
        return fail("the call of @" + callee.getName().str() + " gives no size for one of its value parameters");
      int64_t size = shaped.getDimSize(site.dim);
      if (values.size() <= site.param)
        values.resize(site.param + 1);
      if (values[site.param] && *values[site.param] != size)
        return fail("the call of @" + callee.getName().str() + " gives one of its value parameters two sizes");
      values[site.param] = size;
      Type &slot = site.result ? results[site.position] : inputs[site.position];
      if (Type sized = withDim(slot, site.dim, size))
        slot = sized;
    }
    SmallVector<Type> bound;
    for (unsigned i = 0; ok && i < inputs.size(); ++i)
      ok = unify(inputs[i], call.getArgs()[i].getType(), bound, values);
    for (unsigned i = 0; ok && i < results.size(); ++i)
      ok = unify(results[i], call->getResult(i).getType(), bound, values);
    // every position is a type parameter that got a concrete type, or a value parameter that got a size
    for (size_t i = 0; ok && i < std::max(bound.size(), values.size()); ++i) {
      bool isValue = i < values.size() && values[i];
      Type t = i < bound.size() ? bound[i] : Type();
      ok = isValue ? !t : (t && !mentionsParam(t));
    }
    if (!ok)
      return fail("the call of @" + callee.getName().str() + " does not give each of its type parameters one concrete type");

    SmallVector<Attribute> keyParts;
    for (size_t i = 0; i < std::max(bound.size(), values.size()); ++i) {
      if (i < values.size() && values[i])
        keyParts.push_back(IntegerAttr::get(IntegerType::get(top.getContext(), 64), *values[i]));
      else
        keyParts.push_back(TypeAttr::get(bound[i]));
    }
    Attribute key = ArrayAttr::get(top.getContext(), keyParts);
    func::FuncOp instance = made.lookup({callee.getOperation(), key});
    if (!instance) {
      instance = callee.clone();
      instance->removeAttr("generics");
      instance.setPrivate();
      // the same instance may be made in several modules (a program's and an imported item's): they are one function, so the linker keeps one
      instance->setAttr("llvm.linkage", LLVM::LinkageAttr::get(top.getContext(), LLVM::Linkage::LinkonceODR));
      AttrTypeReplacer replacer;
      replacer.addReplacement([&](ParamType p) -> std::optional<Type> {
        if (p.getIndex() < bound.size())
          return bound[p.getIndex()];
        return std::nullopt;
      });
      // a `!gen.vector` is a vector once its value parameters have sizes
      replacer.addReplacement([&](LanesType lanes) -> std::optional<Type> {
        SmallVector<int64_t> shape;
        for (int64_t size : lanes.getShape()) {
          if (size >= 0) {
            shape.push_back(size);
            continue;
          }
          size_t i = static_cast<size_t>(-1 - size);
          if (i >= values.size() || !values[i] || ShapedType::isDynamic(*values[i]))
            return std::nullopt;
          shape.push_back(*values[i]);
        }
        Type elem = lanes.getElementType();
        if (auto p = llvm::dyn_cast<ParamType>(elem)) {
          if (p.getIndex() >= bound.size() || !bound[p.getIndex()])
            return std::nullopt;
          elem = bound[p.getIndex()];
        }
        return VectorType::get(shape, elem);
      });
      replacer.recursivelyReplaceElementsIn(instance, /*replaceAttrs=*/true, /*replaceLocs=*/false, /*replaceTypes=*/true);
      top.push_back(instance);
      // the symbol table makes the copy's name unique; it then takes its readable one (`@poly$f64`) when that is free
      symbols.insert(instance);
      std::string wanted = mangled(callee, bound, values);
      if (!symbols.lookup(wanted))
        (void)symbols.rename(instance, StringAttr::get(top.getContext(), wanted));
      std::string why;
      if (failed(lower(instance, why)))
        return fail(why);
      applySizes(instance, sites, values);
      if (failed(lowerValues(instance, sites, values, why)))
        return fail(why);
      made[{callee.getOperation(), key}] = instance;
      ++instances;
      collect(instance);
    }
    OpBuilder b(call);
    auto direct = func::CallOp::create(b, call.getLoc(), instance, call.getArgs());
    call->replaceAllUsesWith(direct.getResults());
    call->erase();
  }
  for (func::FuncOp f : generics)
    f.erase();
  return instances;
}

}
