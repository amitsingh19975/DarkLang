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
  // (a packed one is an integer)
  if (llvm::isa<StructType>(pattern))
    return llvm::isa<LLVM::LLVMStructType, IntegerType>(actual);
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

// MARK: The rules, from DIL
//
// What DIL decides is asked, never copied: the order a struct's fields are laid out in, where a packed struct's fields are, and what a
// `gen` op or `gen.cast` is for concrete types. `gen_dialect.rs` answers with DIL's own code (`physical_order_for`, `bit_offsets_for`,
// `meaning`, `cast_meaning`), so an instance takes exactly the form concrete code has. This file only emits the ops.

struct DarkGenRules {
  void *cx;
  int64_t (*ask)(void *, int32_t, const MlirType *, size_t, int64_t, const char *, int64_t *, size_t);
};

// kCast and kMeaning use `arg == 1` for `{unsigned}`; kLayout returns [size, align] for `types[0]`.
enum Question : int32_t { kOrder = 2, kPacked = 4, kMeaning = 5, kCast = 6, kLayout = 7 };

// The `arg` of a `kPacked` question: the struct's layout flags, and which field (-1 for the bits of the whole), as `field * 4 + layout`.
int64_t packedArg(StructType st, int64_t field) { return field * 4 + static_cast<int64_t>(st.getLayout()); }

constexpr unsigned kPackedFlag = 2;

class Rules {
public:
  explicit Rules(const DarkGenRules *rules) : rules(rules) {}

  // The answer to `q` about `types`, or nothing when DIL has none.
  std::optional<SmallVector<int64_t>> ask(Question q, ArrayRef<Type> types, int64_t arg = -1, StringRef name = "") const {
    SmallVector<MlirType> raw;
    for (Type t : types)
      raw.push_back(wrap(t));
    std::string n = name.str();
    SmallVector<int64_t> out(1024);
    int64_t got = rules->ask(rules->cx, q, raw.data(), raw.size(), arg, n.c_str(), out.data(), out.size());
    if (got < 0)
      return std::nullopt;
    out.resize(static_cast<size_t>(got));
    return out;
  }

  // An answer that is a name (one byte to a number).
  std::optional<std::string> text(Question q, ArrayRef<Type> types, StringRef name = "", int64_t arg = -1) const {
    auto a = ask(q, types, arg, name);
    if (!a)
      return std::nullopt;
    std::string out;
    for (int64_t c : *a)
      out.push_back(static_cast<char>(c));
    return out;
  }

private:
  const DarkGenRules *rules;
};

// A type's bits as an integer, and their width: an integer as it is, a float bitcast, an `index` or a pointer its 64 bits (as
// `lower-packed` takes them).
std::pair<Value, unsigned> toBits(OpBuilder &b, Location loc, Value v) {
  Type t = v.getType();
  auto i64 = IntegerType::get(b.getContext(), 64);
  if (auto i = llvm::dyn_cast<IntegerType>(t))
    return {v, i.getWidth()};
  if (auto f = llvm::dyn_cast<FloatType>(t))
    return {arith::BitcastOp::create(b, loc, IntegerType::get(b.getContext(), f.getWidth()), v).getResult(), f.getWidth()};
  if (llvm::isa<LLVM::LLVMPointerType>(t))
    return {LLVM::PtrToIntOp::create(b, loc, i64, v).getResult(), 64};
  return {arith::IndexCastUIOp::create(b, loc, i64, v).getResult(), 64};
}

// The integer `bits` as a value of `t` (the inverse of `toBits`).
Value fromBits(OpBuilder &b, Location loc, Value bits, Type t) {
  if (llvm::isa<IntegerType>(t))
    return bits;
  if (llvm::isa<FloatType>(t))
    return arith::BitcastOp::create(b, loc, t, bits).getResult();
  if (llvm::isa<LLVM::LLVMPointerType>(t))
    return LLVM::IntToPtrOp::create(b, loc, t, bits).getResult();
  return arith::IndexCastUIOp::create(b, loc, t, bits).getResult();
}

Value intConstant(OpBuilder &b, Location loc, IntegerType t, const APInt &n) {
  return arith::ConstantOp::create(b, loc, IntegerAttr::get(t, n)).getResult();
}

// `x`'s bits at bit `offset` of an integer of type `whole`, the rest zero.
Value put(OpBuilder &b, Location loc, Value x, unsigned offset, IntegerType whole) {
  auto [bits, width] = toBits(b, loc, x);
  Value wide = width < whole.getWidth() ? arith::ExtUIOp::create(b, loc, whole, bits).getResult() : bits;
  if (offset == 0)
    return wide;
  return arith::ShLIOp::create(b, loc, wide, intConstant(b, loc, whole, APInt(whole.getWidth(), offset))).getResult();
}

// The `width` bits at bit `offset` of the integer `from`, as a value of `t`.
Value take(OpBuilder &b, Location loc, Value from, unsigned offset, unsigned width, Type t) {
  auto whole = llvm::cast<IntegerType>(from.getType());
  Value shifted = offset > 0 ? arith::ShRUIOp::create(b, loc, from, intConstant(b, loc, whole, APInt(whole.getWidth(), offset))).getResult() : from;
  Value narrow = width < whole.getWidth() ? arith::TruncIOp::create(b, loc, IntegerType::get(b.getContext(), width), shifted).getResult() : shifted;
  return fromBits(b, loc, narrow, t);
}

// The value a `gen` op is for its now concrete types, built before it: `zero`, `one` and an integer's `neg` as DIL makes them, the rest as
// DIL's meaning table says.
FailureOr<Value> meaning(OpBuilder &b, Operation *op, const Rules &rules) {
  Location loc = op->getLoc();
  StringRef name = op->getName().stripDialect();
  if (name == "sizeof" || name == "alignof") {
    auto attr = op->getAttrOfType<TypeAttr>("target_type");
    if (!attr)
      return failure();
    auto layout = rules.ask(kLayout, {attr.getValue()});
    if (!layout || layout->size() < 2)
      return failure();
    int64_t val = name == "sizeof" ? (*layout)[0] : (*layout)[1];
    return arith::ConstantIndexOp::create(b, loc, val).getResult();
  }
  Type ty = op->getNumOperands() ? op->getOperand(0).getType() : op->getResult(0).getType();
  Type elem = getElementTypeOrSelf(ty);
  bool isInt = llvm::isa<IntegerType, IndexType>(elem), isFloat = llvm::isa<FloatType>(elem);
  if (!isInt && !isFloat)
    return failure();
  if (name == "zero")
    return arith::ConstantOp::create(b, loc, llvm::cast<TypedAttr>(b.getZeroAttr(ty))).getResult();
  if (name == "one")
    return arith::ConstantOp::create(b, loc, llvm::cast<TypedAttr>(b.getOneAttr(ty))).getResult();
  if (name == "neg" && isInt) {
    Value zero = arith::ConstantOp::create(b, loc, llvm::cast<TypedAttr>(b.getZeroAttr(ty))).getResult();
    return arith::SubIOp::create(b, loc, zero, op->getOperand(0)).getResult();
  }
  std::optional<std::string> what;
  std::string predicate;
  Type result = op->getResult(0).getType();
  if (name == "cast") {
    // `{unsigned}`: the integer side is unsigned (extui, uitofp, fptoui)
    what = rules.text(kCast, {ty, result}, "", op->hasAttr("unsigned") ? 1 : 0);
    if (what && what->empty())
      return op->getOperand(0);
  } else {
    what = rules.text(kMeaning, {ty}, op->getName().getStringRef(), op->hasAttr("unsigned") ? 1 : 0);
    if (what) {
      size_t zero = what->find('\0');
      if (zero != std::string::npos) {
        predicate = what->substr(zero + 1);
        what->resize(zero);
      }
    }
  }
  if (!what || what->empty())
    return failure();
  OperationState state(loc, *what);
  state.addOperands(op->getOperands());
  state.addTypes(result);
  if (!predicate.empty()) {
    if (*what == "arith.cmpi") {
      auto p = arith::symbolizeCmpIPredicate(predicate);
      if (!p)
        return failure();
      state.addAttribute("predicate", arith::CmpIPredicateAttr::get(b.getContext(), *p));
    } else {
      auto p = arith::symbolizeCmpFPredicate(predicate);
      if (!p)
        return failure();
      state.addAttribute("predicate", arith::CmpFPredicateAttr::get(b.getContext(), *p));
    }
  }
  return b.create(state)->getResult(0);
}

// Rewrites the `gen` ops under `root` to the ops they mean; the name of the first that has none.
LogicalResult lower(Operation *root, std::string &error, const Rules &rules) {
  SmallVector<Operation *> ops;
  // (a `gen.call` is answered by the specialization itself, and the ops of an aggregate and a size by their own lowering)
  root->walk([&](Operation *op) {
    if (op->getDialect() && op->getDialect()->getNamespace() == "gen" &&
        !llvm::isa<CallOp, ValueOp, UndefOp, InsertValueOp, ExtractValueOp, DeferredOp>(op))
      ops.push_back(op);
  });
  for (Operation *op : ops) {
    OpBuilder b(op);
    // a call of the function the instance was given for its type, or nothing to do
    if (llvm::isa<DropOp>(op)) {
      if (op->getAttrOfType<StringAttr>("fn")) {
        error = "a value that has to be consumed by hand is dropped by gen.drop";
        return failure();
      }
      if (auto fn = op->getAttrOfType<FlatSymbolRefAttr>("fn"))
        func::CallOp::create(b, op->getLoc(), fn.getValue(), TypeRange{}, op->getOperands());
      op->erase();
      continue;
    }
    FailureOr<Value> value = meaning(b, op, rules);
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

// What drops a value of `t`: the function `drops` (a call's `gen.drops`, by position) names for the parameter `t` is.
static Attribute dropOf(ArrayAttr drops, Type t) {
  auto param = llvm::dyn_cast<ParamType>(t);
  if (!param || !drops || param.getIndex() >= drops.size())
    return {};
  Attribute entry = drops[param.getIndex()];
  return llvm::isa<FlatSymbolRefAttr, StringAttr>(entry) ? entry : Attribute();
}

// Gives an instance, while its types still name the parameters, what their values are dropped with: each `gen.drop` of one
// gets its function, and each call that passes a parameter on passes the function on with it. What a call says itself stands.
static void bindDrops(func::FuncOp instance, ArrayAttr drops) {
  if (!drops)
    return;
  instance.walk([&](Operation *op) {
    if (auto drop = llvm::dyn_cast<DropOp>(op)) {
      if (auto fn = dropOf(drops, drop.getOperands().front().getType()))
        op->setAttr("fn", fn);
      return;
    }
    if (!llvm::isa<CallOp>(op))
      return;
    auto types = op->getAttrOfType<ArrayAttr>("gen.types");
    if (!types)
      return;
    auto own = op->getAttrOfType<ArrayAttr>("gen.drops");
    SmallVector<Attribute> list;
    bool any = false;
    for (auto [j, entry] : llvm::enumerate(types)) {
      Attribute fn = own && j < own.size() && llvm::isa<FlatSymbolRefAttr, StringAttr>(own[j]) ? own[j] : Attribute();
      if (!fn)
        if (auto t = llvm::dyn_cast<TypeAttr>(entry))
          fn = dropOf(drops, t.getValue());
      any |= static_cast<bool>(fn);
      list.push_back(fn ? fn : Attribute(UnitAttr::get(op->getContext())));
    }
    if (any)
      op->setAttr("gen.drops", ArrayAttr::get(op->getContext(), list));
  });
}

// The types an instance has: a type parameter is what it was bound to, a placeholder size of a vector or a parameter length of an array the
// size it was bound to, and a `!gen.struct`/`!gen.array` the form DIL gives it (asked: see `Rules`): a struct an `!llvm.struct` in DIL's
// order (an `index` field held as an `i64`), a packed struct the integer of its bits.
struct Concrete {
  ArrayRef<Type> bound;
  ArrayRef<std::optional<int64_t>> values;
  const Rules &rules;

  std::optional<int64_t> size(unsigned i) const {
    if (i < values.size() && values[i] && !ShapedType::isDynamic(*values[i]))
      return *values[i];
    return std::nullopt;
  }

  static Type stored(Type t) {
    return llvm::isa<IndexType>(t) ? Type(IntegerType::get(t.getContext(), 64)) : t;
  }

  SmallVector<Type> fields(ArrayRef<Type> declared) {
    SmallVector<Type> out;
    for (Type f : declared)
      out.push_back((*this)(f));
    return out;
  }

  // The declared fields of `st` in the order they are laid out.
  SmallVector<unsigned> order(StructType st) {
    SmallVector<unsigned> order;
    for (unsigned i = 0; i < st.getFields().size(); ++i)
      order.push_back(i);
    if (st.getLayout() & kPackedFlag)
      return order;
    if (auto asked = rules.ask(kOrder, fields(st.getFields()), st.getLayout())) {
      order.clear();
      for (int64_t i : *asked)
        order.push_back(static_cast<unsigned>(i));
    }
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
      if (st.getLayout() & kPackedFlag) {
        auto bits = rules.ask(kPacked, fields(st.getFields()), packedArg(st, -1));
        if (!bits || bits->empty() || (*bits)[0] <= 0)
          return t;
        return IntegerType::get(t.getContext(), static_cast<unsigned>((*bits)[0]));
      }
      SmallVector<Type> laid;
      for (unsigned i : order(st))
        laid.push_back(stored((*this)(st.getFields()[i])));
      return LLVM::LLVMStructType::getLiteral(t.getContext(), laid);
    }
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

// The `gen` ops of a struct or an array in an instance, whose types are concrete now: of a packed struct (an integer) the bits at the
// offsets DIL gave (`bitoffset`, `bitwidth`), as `lower-packed` makes them; of another the `llvm` ops at the place the layout gave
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
      if (auto whole = llvm::dyn_cast<IntegerType>(u.getType()))
        made = intConstant(b, loc, whole, APInt(whole.getWidth(), 0));
      else
        made = LLVM::UndefOp::create(b, loc, u.getType()).getResult();
    } else if (auto bitoffset = op->getAttrOfType<IntegerAttr>("bitoffset")) {
      unsigned offset = static_cast<unsigned>(bitoffset.getInt());
      unsigned width = static_cast<unsigned>(op->getAttrOfType<IntegerAttr>("bitwidth").getInt());
      if (auto e = llvm::dyn_cast<ExtractValueOp>(op)) {
        made = take(b, loc, e.getContainer(), offset, width, e.getType());
      } else {
        auto in = llvm::cast<InsertValueOp>(op);
        auto whole = llvm::cast<IntegerType>(in.getContainer().getType());
        // the field's bits cleared, then the new ones in
        APInt mask = APInt::getBitsSet(whole.getWidth(), offset, offset + width);
        Value held = arith::AndIOp::create(b, loc, in.getContainer(), intConstant(b, loc, whole, mask)).getResult();
        Value cleared = arith::XOrIOp::create(b, loc, in.getContainer(), held).getResult();
        made = arith::OrIOp::create(b, loc, cleared, put(b, loc, in.getValue(), offset, whole)).getResult();
      }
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

// Each `gen.op` of an instance as the op it defers, now that its types are concrete: the same operands, results, attributes and regions.
void restoreDeferred(func::FuncOp instance) {
  SmallVector<DeferredOp> ops;
  instance.walk([&](DeferredOp op) { ops.push_back(op); });
  for (DeferredOp op : ops) {
    OpBuilder b(op);
    OperationState state(op.getLoc(), op.getDeferred());
    state.addOperands(op.getArgs());
    state.addTypes(op.getResultTypes());
    for (NamedAttribute a : op->getAttrs())
      if (a.getName() != op.getDeferredAttrName())
        state.addAttribute(a.getName(), a.getValue());
    for (Region &r : op.getBodies())
      state.addRegion()->takeBody(r);
    Operation *made = b.create(state);
    op->replaceAllUsesWith(made->getResults());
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
int dark_mlir_gen_specialize(MlirOperation module, const DarkGenRules *asked, char *error, size_t capacity) {
  Rules rules(asked);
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
    if (!isGeneric(f) && failed(lower(f, why, rules)))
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
    // two calls with one set of types and different drop functions are two instances
    auto drops = call->getAttrOfType<ArrayAttr>("gen.drops");
    if (drops)
      keyParts.push_back(drops);
    Attribute key = ArrayAttr::get(top.getContext(), keyParts);
    func::FuncOp instance = made.lookup({callee.getOperation(), key});
    if (!instance) {
      instance = callee.clone();
      instance->removeAttr("generics");
      instance.setPrivate();
      // the same instance may be made in several modules (a program's and an imported item's): they are one function, so the linker keeps one
      if (!instance.isExternal())
        instance->setAttr("llvm.linkage", LLVM::LinkageAttr::get(top.getContext(), LLVM::Linkage::LinkonceODR));
      Concrete concrete{bound, values, rules};
      auto i64 = IntegerType::get(top.getContext(), 64);
      auto number = [&](int64_t n) { return IntegerAttr::get(i64, n); };
      bool unanswered = false;
      // where a struct's field is, found before the types are replaced, while the struct still says what its fields are in declared order:
      // the place in the laid-out struct, or a packed struct's bits
      instance.walk([&](Operation *op) {
        if (!llvm::isa<InsertValueOp, ExtractValueOp>(op))
          return;
        int64_t declared = op->getAttrOfType<IntegerAttr>("position").getInt();
        auto st = llvm::dyn_cast<StructType>(op->getOperand(0).getType());
        if (st && (st.getLayout() & kPackedFlag)) {
          auto bits = rules.ask(kPacked, concrete.fields(st.getFields()), packedArg(st, declared));
          if (!bits || bits->size() < 2) {
            unanswered = true;
            return;
          }
          op->setAttr("bitoffset", number((*bits)[0]));
          op->setAttr("bitwidth", number((*bits)[1]));
          return;
        }
        op->setAttr("physical", number(st ? concrete.place(st, declared) : declared));
      });
      if (unanswered)
        return fail("@" + callee.getName().str() + ": DIL has no layout for a struct of the types its call gives");
      bindDrops(instance, drops);
      AttrTypeReplacer replacer;
      replacer.addReplacement([&](ParamType p) -> std::optional<Type> {
        if (p.getIndex() < bound.size())
          return bound[p.getIndex()];
        return std::nullopt;
      });
      replacer.addReplacement([&](VectorType v) -> std::optional<Type> { return concrete(v); });
      replacer.addReplacement([&](StructType st) -> std::optional<Type> { return concrete(st); });
      replacer.addReplacement([&](ArrayType a) -> std::optional<Type> { return concrete(a); });
      replacer.recursivelyReplaceElementsIn(instance, /*replaceAttrs=*/true, /*replaceLocs=*/false, /*replaceTypes=*/true);
      lowerAggregates(instance);
      restoreDeferred(instance);
      top.push_back(instance);
      // the symbol table makes the copy's name unique; it then takes its readable one (`@poly$f64`) when that is free
      symbols.insert(instance);
      std::string wanted = mangled(callee, bound, values);
      if (!symbols.lookup(wanted))
        (void)symbols.rename(instance, StringAttr::get(top.getContext(), wanted));
      std::string why;
      if (failed(lower(instance, why, rules)))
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
