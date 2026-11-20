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
#include "llvm/ExecutionEngine/Orc/ExecutorProcessControl.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/MapperJITLinkMemoryManager.h"
#include "llvm/ExecutionEngine/Orc/MemoryMapper.h"
#include "llvm/ExecutionEngine/Orc/ObjectLinkingLayer.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/TargetSelect.h"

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
// Compiles each module with one target machine made once: the default compiler makes a new one for every module (the CPU's features are parsed again each
// time), which is a good part of what a small module costs. A target machine is not safe to share between threads, so one compile runs at a time.
class OneMachineCompiler : public IRCompileLayer::IRCompiler {
public:
  explicit OneMachineCompiler(std::unique_ptr<TargetMachine> tm)
      : IRCompiler(irManglingOptionsFromTargetOptions(tm->Options)), machine(std::move(tm)), compiler(*machine) {}

  Expected<std::unique_ptr<MemoryBuffer>> operator()(Module &m) override {
    std::lock_guard<std::mutex> lock(mutex);
    return compiler(m);
  }

private:
  std::mutex mutex;
  std::unique_ptr<TargetMachine> machine;
  SimpleCompiler compiler;
};
} // namespace

extern "C" {

// An LLJIT whose platform comes from the ORC runtime archive at `orc_rt` (Mach-O or ELF, by host). The result is the same pointer
// LLVMOrcLLJITRef is (the C API's wrap is a reinterpret_cast).
char *dark_lljit_create(const char *orc_rt, void **out) {
  InitializeNativeTarget();
  InitializeNativeTargetAsmPrinter();
  InitializeNativeTargetAsmParser();
  auto jit = LLJITBuilder()
                 .setObjectLinkingLayerCreator([](ExecutionSession &es) -> Expected<std::unique_ptr<ObjectLayer>> {
                   // every object of the session is placed inside one reserved slab: the runtime's code and what it links against must be
                   // within 32 bits of each other (arm64 relocations), which separate allocations do not promise
                   auto manager = MapperJITLinkMemoryManager::CreateWithMapper<InProcessMemoryMapper>(1024ull * 1024 * 1024);
                   if (!manager) return manager.takeError();
                   return std::make_unique<ObjectLinkingLayer>(es, std::move(*manager));
                 })
                 .setCompileFunctionCreator([](JITTargetMachineBuilder jtmb) -> Expected<std::unique_ptr<IRCompileLayer::IRCompiler>> {
                   auto tm = jtmb.createTargetMachine();
                   if (!tm) return tm.takeError();
                   return std::make_unique<OneMachineCompiler>(std::move(*tm));
                 })
                 .setPlatformSetUp(ExecutorNativePlatform(orc_rt))
                 .create();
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
