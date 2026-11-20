// What LLVM says an integer op costs on a target: its own cost tables (`TargetTransformInfo`), which are made per core by the people who know the cores.
// `dark_llvm_costs` fills `out` with eight numbers: add, shift, multiply, minimum, unsigned divide, change of width, compare, select, as the cost of one in
// the unit LLVM uses (about a cycle of latency). It returns 0 when LLVM does not know the target (the numbers are then not filled in).

#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"

#include <memory>
#include <mutex>
#include <optional>
#include <string>

using namespace llvm;

extern "C" {

int dark_llvm_costs(const char *triple_text, const char *cpu, const char *features, unsigned kind, unsigned *out) {
  static std::once_flag once;
  std::call_once(once, [] {
    InitializeAllTargetInfos();
    InitializeAllTargets();
    InitializeAllTargetMCs();
  });
  Triple triple{std::string(triple_text)};
  std::string error;
  const Target *target = TargetRegistry::lookupTarget(triple, error);
  if (!target)
    return 0;
  TargetOptions options;
  std::unique_ptr<TargetMachine> machine(target->createTargetMachine(triple, cpu, features, options, std::nullopt));
  if (!machine)
    return 0;
  LLVMContext context;
  Module module("costs", context);
  module.setDataLayout(machine->createDataLayout());
  module.setTargetTriple(triple);
  Function *function = Function::Create(FunctionType::get(Type::getVoidTy(context), false), Function::ExternalLinkage, "f", module);
  function->addFnAttr("target-cpu", cpu);
  if (features && *features)
    function->addFnAttr("target-features", features);
  TargetTransformInfo tti = machine->getTargetTransformInfo(*function);

  using Kind = TargetTransformInfo::TargetCostKind;
  Kind k = kind == 0 ? TargetTransformInfo::TCK_Latency : kind == 1 ? TargetTransformInfo::TCK_RecipThroughput : TargetTransformInfo::TCK_CodeSize;
  Type *i64 = Type::getInt64Ty(context);
  Type *i32 = Type::getInt32Ty(context);
  Type *i1 = Type::getInt1Ty(context);
  auto value = [](InstructionCost c) -> unsigned {
    if (!c.isValid())
      return 0;
    long long v = c.getValue();
    return v < 0 ? 0 : static_cast<unsigned>(v);
  };
  out[0] = value(tti.getArithmeticInstrCost(Instruction::Add, i64, k));
  out[1] = value(tti.getArithmeticInstrCost(Instruction::Shl, i64, k));
  out[2] = value(tti.getArithmeticInstrCost(Instruction::Mul, i64, k));
  IntrinsicCostAttributes minimum(Intrinsic::smin, i64, {i64, i64});
  out[3] = value(tti.getIntrinsicInstrCost(minimum, k));
  out[4] = value(tti.getArithmeticInstrCost(Instruction::UDiv, i64, k));
  out[5] = value(tti.getCastInstrCost(Instruction::ZExt, i64, i32, TargetTransformInfo::CastContextHint::None, k));
  out[6] = value(tti.getCmpSelInstrCost(Instruction::ICmp, i64, i1, CmpInst::ICMP_SLT, k));
  out[7] = value(tti.getCmpSelInstrCost(Instruction::Select, i64, i1, CmpInst::ICMP_SLT, k));
  return 1;
}

} // extern "C"
