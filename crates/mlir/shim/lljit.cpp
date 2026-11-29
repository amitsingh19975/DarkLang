// The part of ORC that LLVM's C API does not have: an LLJIT with a platform (so the initializers of loaded objects and archives can run),
// and `LLJIT::initialize`. Errors come back as malloc'd messages (null on success); free them with `free`.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ExecutionEngine/Orc/CompileUtils.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/IRCompileLayer.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/ExecutionEngine/Orc/Debugging/DebuggerSupport.h"
#include "llvm/ExecutionEngine/Orc/EHFrameRegistrationPlugin.h"
#include "llvm/ExecutionEngine/Orc/Shared/ExecutorAddress.h"
#include "llvm/ExecutionEngine/Orc/Shared/WrapperFunctionUtils.h"
#include "llvm/ExecutionEngine/Orc/TargetProcess/RegisterEHFrames.h"
#include "llvm/ExecutionEngine/Orc/ExecutorProcessControl.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/MapperJITLinkMemoryManager.h"
#include "llvm/ExecutionEngine/Orc/MemoryMapper.h"
#include "llvm/ExecutionEngine/Orc/ObjectLinkingLayer.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm-c/Types.h"

#include <cstdlib>
#include <mutex>
#include <cstring>
#include <memory>
#include <string>

using namespace llvm;
using namespace llvm::orc;

static char *message(Error e) {
  std::string text = toString(std::move(e));
  char *out = static_cast<char *>(std::malloc(text.size() + 1));
  std::memcpy(out, text.c_str(), text.size() + 1);
  return out;
}

namespace {
// Reuses two persistent TargetMachines: a fast O1-codegen machine (`CodeGenOptLevel::Less`,
// keeping loop variables in registers while skipping middle-end optimization) for quick-tier
// modules tagged `"dark.quick"`, and a default optimizing machine for full-tier modules.
// Avoids re-parsing CPU features per module and lets quick and full compiles overlap.
class TieredCompiler : public IRCompileLayer::IRCompiler {
public:
  TieredCompiler(std::unique_ptr<TargetMachine> opt_tm, std::unique_ptr<TargetMachine> fast_tm)
      : IRCompiler(irManglingOptionsFromTargetOptions(opt_tm->Options)),
        opt_machine(std::move(opt_tm)),
        fast_machine(std::move(fast_tm)),
        opt_compiler(*opt_machine),
        fast_compiler(*fast_machine) {}

  Expected<std::unique_ptr<MemoryBuffer>> operator()(Module &m) override {
    if (m.getModuleFlag("dark.quick") != nullptr) {
      std::lock_guard<std::mutex> lock(fast_mutex);
      return fast_compiler(m);
    }
    std::lock_guard<std::mutex> lock(opt_mutex);
    return opt_compiler(m);
  }

private:
  std::mutex opt_mutex;
  std::mutex fast_mutex;
  std::unique_ptr<TargetMachine> opt_machine;
  std::unique_ptr<TargetMachine> fast_machine;
  SimpleCompiler opt_compiler;
  SimpleCompiler fast_compiler;
};
} // namespace

#if defined(__s390x__)
// Whether an `.eh_frame` section holds an FDE (a record whose id is not 0, the id of a CIE). libgcc keeps registered frames by the code their
// FDEs cover: a section with none (the one of an object of data alone) covers nothing, so registering it records nothing, and deregistering it
// later fails libgcc's assert, which aborts.
static bool has_fde(const char *at, size_t size) {
  const char *end = at + size;
  while (at + 8 <= end) {
    uint32_t length, id;
    std::memcpy(&length, at, 4);
    if (length == 0) return false;
    // (the 64-bit form, which LLVM does not emit: taken as having one)
    if (length == 0xffffffffu) return true;
    std::memcpy(&id, at + 4, 4);
    if (id != 0) return true;
    at += 4 + size_t(length);
  }
  return false;
}

// ORC's actions that register and deregister an object's `.eh_frame` when its memory is finalized and freed, for a section with an FDE only.
static shared::CWrapperFunctionBuffer register_frames(const char *data, size_t size) {
  using namespace shared;
  return WrapperFunction<SPSError(SPSExecutorAddrRange)>::handle(data, size, [](ExecutorAddrRange range) -> Error {
           if (!has_fde(range.Start.toPtr<const char *>(), range.size())) return Error::success();
           return registerEHFrameSection(range.Start.toPtr<const void *>(), range.size());
         })
      .release();
}
static shared::CWrapperFunctionBuffer deregister_frames(const char *data, size_t size) {
  using namespace shared;
  return WrapperFunction<SPSError(SPSExecutorAddrRange)>::handle(data, size, [](ExecutorAddrRange range) -> Error {
           if (!has_fde(range.Start.toPtr<const char *>(), range.size())) return Error::success();
           return deregisterEHFrameSection(range.Start.toPtr<const void *>(), range.size());
         })
      .release();
}
#endif

extern "C" {

// Marks an LLVM module so `TieredCompiler` compiles it with the `CodeGenOptLevel::None` fast backend.
void dark_llvm_mark_quick(LLVMModuleRef mod) {
  if (auto *m = unwrap(mod)) {
    m->addModuleFlag(Module::Override, "dark.quick", 1u);
  }
}

// Creates an LLJIT with `TieredCompiler`. If `orc_rt` is non-null, attaches `ExecutorNativePlatform`
// and a single 1 GiB reserved slab so arm64 relocations stay within 32 bits.
char *dark_lljit_create(const char *orc_rt, void **out) {
  InitializeNativeTarget();
  InitializeNativeTargetAsmPrinter();
  InitializeNativeTargetAsmParser();
  auto builder = LLJITBuilder();
  builder.setCompileFunctionCreator(
      [](JITTargetMachineBuilder jtmb) -> Expected<std::unique_ptr<IRCompileLayer::IRCompiler>> {
        auto opt_tm = jtmb.createTargetMachine();
        if (!opt_tm) return opt_tm.takeError();
        JITTargetMachineBuilder fast_jtmb = jtmb;
        fast_jtmb.setCodeGenOptLevel(CodeGenOptLevel::Less);
        auto fast_tm = fast_jtmb.createTargetMachine();
        if (!fast_tm) return fast_tm.takeError();
        return std::make_unique<TieredCompiler>(std::move(*opt_tm), std::move(*fast_tm));
      });
#if defined(__s390x__)
  // LLJIT links SystemZ code with RuntimeDyld, and registering code with a debugger takes JITLink, which has SystemZ too: link with it, and
  // register each object's unwind tables (what LLJIT does when it picks JITLink itself, but skipping a section with no FDE: see `has_fde`), so
  // the unwinder walks JIT frames
  if (orc_rt == nullptr) {
    builder.setObjectLinkingLayerCreator([](ExecutionSession &es) -> Expected<std::unique_ptr<ObjectLayer>> {
      auto layer = std::make_unique<ObjectLinkingLayer>(es);
      layer->addPlugin(std::make_unique<EHFrameRegistrationPlugin>(ExecutorAddr::fromPtr(&register_frames),
                                                                   ExecutorAddr::fromPtr(&deregister_frames)));
      return std::unique_ptr<ObjectLayer>(std::move(layer));
    });
  }
#endif
  if (orc_rt != nullptr) {
    builder
        .setObjectLinkingLayerCreator([](ExecutionSession &es) -> Expected<std::unique_ptr<ObjectLayer>> {
          auto manager =
              MapperJITLinkMemoryManager::CreateWithMapper<InProcessMemoryMapper>(1024ull * 1024 * 1024);
          if (!manager) return manager.takeError();
          return std::make_unique<ObjectLinkingLayer>(es, std::move(*manager));
        })
        .setPlatformSetUp(ExecutorNativePlatform(orc_rt));
  }
  auto jit = builder.create();
  if (!jit) return message(jit.takeError());
  *out = reinterpret_cast<void *>(jit->release());
  return nullptr;
}

// Makes the objects this JIT links visible to a debugger (lldb, gdb): each one is registered through the GDB JIT interface
// (`__jit_debug_register_code`) with its DWARF, so breakpoints and stepping work on the machine code ORC made.
char *dark_lljit_enable_debugger(void *jit) {
  auto *j = reinterpret_cast<LLJIT *>(jit);
  if (auto e = enableDebuggerSupport(*j)) return message(std::move(e));
  return nullptr;
}

// Runs the initializers (static constructors, `__attribute__((constructor))`) of what has been loaded into the main dylib since the last call.
char *dark_lljit_initialize(void *jit) {
  auto *j = reinterpret_cast<LLJIT *>(jit);
  if (auto e = j->initialize(j->getMainJITDylib())) return message(std::move(e));
  return nullptr;
}

// Runs the deinitializers (destructors, `atexit`) of the main dylib.
char *dark_lljit_deinitialize(void *jit) {
  auto *j = reinterpret_cast<LLJIT *>(jit);
  if (auto e = j->deinitialize(j->getMainJITDylib())) return message(std::move(e));
  return nullptr;
}

// MLIR's C API has no constructors for the builtin `f80` and `f128` types; the C++ ones are two calls.
MlirType dark_mlir_f80(MlirContext context) { return wrap(mlir::Float80Type::get(unwrap(context))); }
MlirType dark_mlir_f128(MlirContext context) { return wrap(mlir::Float128Type::get(unwrap(context))); }

// The attributes of the `vector` dialect that MLIR's C API cannot make: a combining kind and an iterator type, by name (a null attribute for a name
// that is not one).
MlirAttribute dark_mlir_vector_kind(MlirContext context, const char *name) {
  auto kind = mlir::vector::symbolizeCombiningKind(name);
  if (!kind) return MlirAttribute{nullptr};
  return wrap(mlir::vector::CombiningKindAttr::get(unwrap(context), *kind));
}
// `#arith.fastmath<...>` from names separated by commas (null for a name that is not a flag).
MlirAttribute dark_mlir_fastmath(MlirContext context, const char *names) {
  mlir::arith::FastMathFlags flags = mlir::arith::FastMathFlags::none;
  std::string all(names);
  size_t at = 0;
  while (at <= all.size()) {
    size_t end = all.find(',', at);
    if (end == std::string::npos) end = all.size();
    std::string word = all.substr(at, end - at);
    if (!word.empty()) {
      auto flag = mlir::arith::symbolizeFastMathFlags(word);
      if (!flag) return MlirAttribute{nullptr};
      flags = flags | *flag;
    }
    at = end + 1;
  }
  return wrap(mlir::arith::FastMathFlagsAttr::get(unwrap(context), flags));
}
// `#arith.overflow<...>` from names separated by commas (`nsw`, `nuw`, `none`; null on unknown flag).
MlirAttribute dark_mlir_overflow_flags(MlirContext context, const char *names) {
  mlir::arith::IntegerOverflowFlags flags = mlir::arith::IntegerOverflowFlags::none;
  std::string all(names);
  size_t at = 0;
  while (at <= all.size()) {
    size_t end = all.find(',', at);
    if (end == std::string::npos) end = all.size();
    std::string word = all.substr(at, end - at);
    if (!word.empty()) {
      auto flag = mlir::arith::symbolizeIntegerOverflowFlags(word);
      if (!flag) return MlirAttribute{nullptr};
      flags = flags | *flag;
    }
    at = end + 1;
  }
  return wrap(mlir::arith::IntegerOverflowFlagsAttr::get(unwrap(context), flags));
}
MlirAttribute dark_mlir_iterator_type(MlirContext context, const char *name) {
  auto kind = mlir::vector::symbolizeIteratorType(name);
  if (!kind) return MlirAttribute{nullptr};
  return wrap(mlir::vector::IteratorTypeAttr::get(unwrap(context), *kind));
}
}

// ---- stopping native code from inside ----
//
// A refused memory access in checked native code has to leave the generated frames and come back to the call that started them. `setjmp` and `longjmp`
// do that; they cannot be written in Rust (a function that returns twice). The frames jumped over are generated code, the runtime's check functions and
// the VM's call of the entry, none of which has anything to run on the way out.

#include <csetjmp>

namespace {
struct Guard {
  jmp_buf env;
  Guard *previous;
};
thread_local Guard *innermost = nullptr;
} // namespace

// Calls `f(data)`; 1 when it returned, 0 when `dark_guard_abort` was called inside it.
extern "C" int dark_guard_run(void (*f)(void *), void *data) {
  Guard guard;
  guard.previous = innermost;
  innermost = &guard;
  if (_setjmp(guard.env) == 0) {
    f(data);
    innermost = guard.previous;
    return 1;
  }
  innermost = guard.previous;
  return 0;
}

extern "C" int dark_guard_active() { return innermost != nullptr; }

extern "C" void dark_guard_abort() {
  if (innermost != nullptr) {
    _longjmp(innermost->env, 1);
  }
  std::abort();
}
