// `gen-specialize` (crates/dil/src/doc/generics.md, stage 4): the MLIR side of `specialize`. A generic function (a `func.func` with a
// `generics` attribute) has its type parameters as `!gen.param<i>` and what it does to them as `gen` ops. For each call of one with concrete
// types this makes an instance: a copy with every `!gen.param<i>` replaced by the type the call binds, and its `gen` ops rewritten to the
// `arith` ops they mean (the same table as DIL's `generic::meaning`). Calls inside an instance are specialized in turn; one instance serves
// every call with the same types. The generic functions are removed at the end, so what reaches `convert-to-llvm` is plain code.

#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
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

// Matches `pattern` (which may mention parameters) against the concrete `actual`, recording what each parameter must be.
bool unify(Type pattern, Type actual, SmallVectorImpl<Type> &bound) {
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
  if (auto pv = llvm::dyn_cast<VectorType>(pattern)) {
    auto av = llvm::dyn_cast<VectorType>(actual);
    return av && pv.getShape() == av.getShape() && pv.getScalableDims() == av.getScalableDims() &&
           unify(pv.getElementType(), av.getElementType(), bound);
  }
  if (auto pm = llvm::dyn_cast<MemRefType>(pattern)) {
    auto am = llvm::dyn_cast<MemRefType>(actual);
    return am && pm.getShape() == am.getShape() && pm.getLayout() == am.getLayout() &&
           pm.getMemorySpace() == am.getMemorySpace() && unify(pm.getElementType(), am.getElementType(), bound);
  }
  if (auto pt = llvm::dyn_cast<RankedTensorType>(pattern)) {
    auto at = llvm::dyn_cast<RankedTensorType>(actual);
    return at && pt.getShape() == at.getShape() && unify(pt.getElementType(), at.getElementType(), bound);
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

std::string mangled(func::FuncOp callee, ArrayRef<Type> bound) {
  std::string name = callee.getName().str();
  for (Type t : bound) {
    std::string text;
    llvm::raw_string_ostream os(text);
    t.print(os);
    os.flush();
    name += '$';
    for (char c : text)
      name += (std::isalnum(static_cast<unsigned char>(c)) || c == '_') ? c : '_';
  }
  return name;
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
    if (op->getDialect() && op->getDialect()->getNamespace() == "gen" && !llvm::isa<CallOp>(op))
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
    SmallVector<Type> bound;
    bool ok = sig.getNumInputs() == call.getArgs().size() && sig.getNumResults() == call->getNumResults();
    for (unsigned i = 0; ok && i < sig.getNumInputs(); ++i)
      ok = unify(sig.getInput(i), call.getArgs()[i].getType(), bound);
    for (unsigned i = 0; ok && i < sig.getNumResults(); ++i)
      ok = unify(sig.getResult(i), call->getResult(i).getType(), bound);
    for (Type t : bound)
      ok = ok && t && !mentionsParam(t);
    if (!ok)
      return fail("the call of @" + callee.getName().str() + " does not give each of its type parameters one concrete type");

    Attribute key = ArrayAttr::get(top.getContext(), llvm::to_vector(llvm::map_range(bound, [](Type t) -> Attribute { return TypeAttr::get(t); })));
    func::FuncOp instance = made.lookup({callee.getOperation(), key});
    if (!instance) {
      instance = callee.clone();
      instance->removeAttr("generics");
      instance.setPrivate();
      AttrTypeReplacer replacer;
      replacer.addReplacement([&](ParamType p) -> std::optional<Type> {
        if (p.getIndex() < bound.size())
          return bound[p.getIndex()];
        return std::nullopt;
      });
      replacer.recursivelyReplaceElementsIn(instance, /*replaceAttrs=*/true, /*replaceLocs=*/false, /*replaceTypes=*/true);
      top.push_back(instance);
      // the symbol table makes the copy's name unique; it then takes its readable one (`@poly$f64`) when that is free
      symbols.insert(instance);
      std::string wanted = mangled(callee, bound);
      if (!symbols.lookup(wanted))
        (void)symbols.rename(instance, StringAttr::get(top.getContext(), wanted));
      std::string why;
      if (failed(lower(instance, why)))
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
