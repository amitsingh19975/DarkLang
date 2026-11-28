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
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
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

// A vector's size that is a value parameter: `kPlaceholder + i` (`gen_dialect::PLACEHOLDER` on the Rust side), a number no real vector has.
constexpr int64_t kPlaceholder = int64_t(1) << 20;
constexpr int64_t kPlaceholders = 4096;

std::optional<unsigned> placeholder(int64_t size) {
  if (size >= kPlaceholder && size < kPlaceholder + kPlaceholders)
    return static_cast<unsigned>(size - kPlaceholder);
  return std::nullopt;
}

bool bindValue(SmallVectorImpl<std::optional<int64_t>> &values, unsigned i, int64_t size) {
  if (values.size() <= i)
    values.resize(i + 1);
  if (values[i] && *values[i] != size)
    return false;
  values[i] = size;
  return true;
}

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
  // a struct with a parameter in it: what its fields are is the call's `gen.types`, and the actual one is laid out already
  if (llvm::isa<StructType>(pattern))
    return llvm::isa<LLVM::LLVMStructType>(actual);
  if (auto pa = llvm::dyn_cast<ArrayType>(pattern)) {
    auto aa = llvm::dyn_cast<LLVM::LLVMArrayType>(actual);
    if (!aa)
      return false;
    int64_t length = pa.getLength();
    if (length < 0)
      return bindValue(values, static_cast<unsigned>(-1 - length), aa.getNumElements());
    return length == static_cast<int64_t>(aa.getNumElements());
  }
  // a vector's size may be a placeholder of a value parameter
  if (auto pv = llvm::dyn_cast<VectorType>(pattern)) {
    auto av = llvm::dyn_cast<VectorType>(actual);
    if (!av || pv.getRank() != av.getRank() || pv.getScalableDims() != av.getScalableDims())
      return false;
    for (auto [size, actualSize] : llvm::zip(pv.getShape(), av.getShape())) {
      if (auto i = placeholder(size)) {
        if (!bindValue(values, *i, actualSize))
          return false;
      } else if (size != actualSize) {
        return false;
      }
    }
    return unify(pv.getElementType(), av.getElementType(), bound, values);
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
    if (op->getDialect() && op->getDialect()->getNamespace() == "gen" &&
        !llvm::isa<CallOp, ValueOp, UndefOp, InsertValueOp, ExtractValueOp, UnionMakeOp, UnionExtractOp>(op))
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

// The types an instance has: a type parameter is what it was bound to, a placeholder size of a vector or a parameter length of an array the
// size it was bound to, and a `!gen.struct`/`!gen.array` the `llvm` one (a struct's fields in DIL's order: by decreasing alignment when it may
// be reordered, a stable sort, else as declared; an `index` field held as an `i64`, as the `struct` dialect writes it).
struct Concrete {
  ArrayRef<Type> bound;
  ArrayRef<std::optional<int64_t>> values;
  DataLayout &layout;

  std::optional<int64_t> size(unsigned i) const {
    if (i < values.size() && values[i] && !ShapedType::isDynamic(*values[i]))
      return *values[i];
    return std::nullopt;
  }

  static Type stored(Type t) {
    return llvm::isa<IndexType>(t) ? Type(IntegerType::get(t.getContext(), 64)) : t;
  }

  // The declared fields of `st` in the order they are laid out.
  SmallVector<unsigned> order(StructType st) {
    SmallVector<unsigned> order;
    SmallVector<uint64_t> aligns;
    for (auto [i, f] : llvm::enumerate(st.getFields())) {
      order.push_back(static_cast<unsigned>(i));
      aligns.push_back(layout.getTypeABIAlignment(stored((*this)(f))));
    }
    if (st.getReorder())
      std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) { return aligns[a] > aligns[b]; });
    return order;
  }

  // Where the field declared at `declared` is in the laid-out struct.
  int64_t place(StructType st, int64_t declared) {
    SmallVector<unsigned> o = order(st);
    return std::find(o.begin(), o.end(), static_cast<unsigned>(declared)) - o.begin();
  }

  Type operator()(Type t) {
    if (auto p = llvm::dyn_cast<ParamType>(t))
      return p.getIndex() < bound.size() && bound[p.getIndex()] ? bound[p.getIndex()] : t;
    if (auto v = llvm::dyn_cast<VectorType>(t)) {
      SmallVector<int64_t> shape;
      for (int64_t s : v.getShape()) {
        auto i = placeholder(s);
        shape.push_back(i && size(*i) ? *size(*i) : s);
      }
      return VectorType::get(shape, (*this)(v.getElementType()), v.getScalableDims());
    }
    if (auto st = llvm::dyn_cast<StructType>(t)) {
      SmallVector<Type> fields;
      for (unsigned i : order(st))
        fields.push_back(stored((*this)(st.getFields()[i])));
      return LLVM::LLVMStructType::getLiteral(t.getContext(), fields);
    }
    // a union is the address of its slot (see `lowerUnions`)
    if (llvm::isa<UnionType>(t))
      return LLVM::LLVMPointerType::get(t.getContext());
    if (auto a = llvm::dyn_cast<ArrayType>(t)) {
      int64_t length = a.getLength();
      if (length < 0) {
        auto known = size(static_cast<unsigned>(-1 - length));
        if (!known)
          return t;
        length = *known;
      }
      return LLVM::LLVMArrayType::get(stored((*this)(a.getElementType())), static_cast<unsigned>(length));
    }
    return t;
  }
};

// The `gen` ops of a struct or an array in an instance, whose types are `llvm`'s now, as the `llvm` ops at the place the layout gave
// (`physical`), with an `index` field cast from the `i64` it is held as.
void lowerAggregates(func::FuncOp instance) {
  SmallVector<Operation *> ops;
  instance.walk([&](Operation *op) {
    if (llvm::isa<UndefOp, InsertValueOp, ExtractValueOp>(op))
      ops.push_back(op);
  });
  for (Operation *op : ops) {
    OpBuilder b(op);
    Location loc = op->getLoc();
    Value made;
    if (auto u = llvm::dyn_cast<UndefOp>(op)) {
      made = LLVM::UndefOp::create(b, loc, u.getType()).getResult();
    } else {
      int64_t at = op->getAttrOfType<IntegerAttr>("physical").getInt();
      if (auto e = llvm::dyn_cast<ExtractValueOp>(op)) {
        Value field = LLVM::ExtractValueOp::create(b, loc, e.getContainer(), ArrayRef<int64_t>{at}).getResult();
        made = llvm::isa<IndexType>(e.getType()) && !llvm::isa<IndexType>(field.getType())
                   ? arith::IndexCastOp::create(b, loc, e.getType(), field).getResult()
                   : field;
      } else {
        auto in = llvm::cast<InsertValueOp>(op);
        Value value = in.getValue();
        if (llvm::isa<IndexType>(value.getType()))
          value = arith::IndexCastOp::create(b, loc, IntegerType::get(b.getContext(), 64), value).getResult();
        made = LLVM::InsertValueOp::create(b, loc, in.getContainer(), value, ArrayRef<int64_t>{at}).getResult();
      }
    }
    op->getResult(0).replaceAllUsesWith(made);
    op->erase();
  }
}

// The union ops of an instance: each `gen.union_make` is a stack slot made at the entry (so a loop does not grow the stack) that the field is
// stored into, and the union is its address; `gen.union_extract` loads the field from it. A union never leaves its function, so the form is
// its own (an `index` field held as an `i64`).
void lowerUnions(func::FuncOp instance) {
  if (instance.isExternal())
    return;
  SmallVector<Operation *> ops;
  instance.walk([&](Operation *op) {
    if (llvm::isa<UnionMakeOp, UnionExtractOp>(op))
      ops.push_back(op);
  });
  if (ops.empty())
    return;
  MLIRContext *ctx = instance.getContext();
  auto i64 = IntegerType::get(ctx, 64);
  auto ptr = LLVM::LLVMPointerType::get(ctx);
  Block &entry = instance.getBody().front();
  OpBuilder top(&entry, entry.begin());
  Value one = LLVM::ConstantOp::create(top, instance.getLoc(), i64, top.getI64IntegerAttr(1)).getResult();
  for (Operation *op : ops) {
    OpBuilder b(op);
    Location loc = op->getLoc();
    if (auto make = llvm::dyn_cast<UnionMakeOp>(op)) {
      uint64_t size = make->getAttrOfType<IntegerAttr>("size").getInt();
      uint64_t align = make->getAttrOfType<IntegerAttr>("align").getInt();
      auto bytes = LLVM::LLVMArrayType::get(IntegerType::get(ctx, 8), std::max<uint64_t>(size, 1));
      Value slot = LLVM::AllocaOp::create(top, loc, ptr, bytes, one, static_cast<unsigned>(align)).getResult();
      Value value = make.getValue();
      if (llvm::isa<IndexType>(value.getType()))
        value = arith::IndexCastOp::create(b, loc, i64, value).getResult();
      LLVM::StoreOp::create(b, loc, value, slot);
      make.getResult().replaceAllUsesWith(slot);
    } else {
      auto extract = llvm::cast<UnionExtractOp>(op);
      Type wanted = extract.getType();
      Type held = llvm::isa<IndexType>(wanted) ? Type(i64) : wanted;
      Value field = LLVM::LoadOp::create(b, loc, held, extract.getUnion_()).getResult();
      if (held != wanted)
        field = arith::IndexCastOp::create(b, loc, wanted, field).getResult();
      extract.getResult().replaceAllUsesWith(field);
    }
    op->erase();
  }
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
  DataLayout layout(top);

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
    // what DIL bound each type parameter to, when it says (`gen.types`: a type, or a unit for a value parameter); a struct's fields cannot be
    // read back from the laid-out struct an argument is
    if (auto given = call->getAttrOfType<ArrayAttr>("gen.types")) {
      for (auto [i, entry] : llvm::enumerate(given)) {
        if (auto t = llvm::dyn_cast<TypeAttr>(entry)) {
          if (bound.size() <= i)
            bound.resize(i + 1);
          bound[i] = t.getValue();
        }
      }
    }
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
      Concrete concrete{bound, values, layout};
      // a struct's field is at the place the instance's layout gives it: found before the types are replaced, while the struct still says
      // what its fields are in declared order
      instance.walk([&](Operation *op) {
        if (!llvm::isa<InsertValueOp, ExtractValueOp>(op))
          return;
        int64_t declared = op->getAttrOfType<IntegerAttr>("position").getInt();
        int64_t at = declared;
        if (auto st = llvm::dyn_cast<StructType>(op->getOperand(0).getType()))
          at = concrete.place(st, declared);
        op->setAttr("physical", IntegerAttr::get(IntegerType::get(top.getContext(), 64), at));
      });
      // a union's slot is as large and as aligned as its largest field, found while the union still says what its fields are
      instance.walk([&](UnionMakeOp make) {
        auto u = llvm::cast<UnionType>(make.getType());
        uint64_t size = 0, align = 1;
        for (Type f : u.getFields()) {
          Type held = Concrete::stored(concrete(f));
          size = std::max<uint64_t>(size, layout.getTypeSize(held).getFixedValue());
          align = std::max<uint64_t>(align, layout.getTypeABIAlignment(held));
        }
        auto i64 = IntegerType::get(top.getContext(), 64);
        make->setAttr("size", IntegerAttr::get(i64, size));
        make->setAttr("align", IntegerAttr::get(i64, align));
      });
      AttrTypeReplacer replacer;
      replacer.addReplacement([&](ParamType p) -> std::optional<Type> {
        if (p.getIndex() < bound.size())
          return bound[p.getIndex()];
        return std::nullopt;
      });
      replacer.addReplacement([&](VectorType v) -> std::optional<Type> { return concrete(v); });
      replacer.addReplacement([&](StructType st) -> std::optional<Type> { return concrete(st); });
      replacer.addReplacement([&](ArrayType a) -> std::optional<Type> { return concrete(a); });
      replacer.addReplacement([&](UnionType u) -> std::optional<Type> { return concrete(u); });
      replacer.recursivelyReplaceElementsIn(instance, /*replaceAttrs=*/true, /*replaceLocs=*/false, /*replaceTypes=*/true);
      lowerAggregates(instance);
      lowerUnions(instance);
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
