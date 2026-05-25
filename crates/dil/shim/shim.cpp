#include "shim.h"

#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrDesc.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCInstPrinter.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/Triple.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

using namespace llvm;

//  MARK: Per-target registration 
// Called from Rust through OnceLock — each executes at most once per process.

extern "C" {

void isa_mc_init_aarch64(void) {
    LLVMInitializeAArch64TargetInfo();
    LLVMInitializeAArch64Target();
    LLVMInitializeAArch64TargetMC();
}

void isa_mc_init_amdgpu(void) {
    LLVMInitializeAMDGPUTargetInfo();
    LLVMInitializeAMDGPUTarget();
    LLVMInitializeAMDGPUTargetMC();
}

void isa_mc_init_arm(void) {
    LLVMInitializeARMTargetInfo();
    LLVMInitializeARMTarget();
    LLVMInitializeARMTargetMC();
}

void isa_mc_init_avr(void) {
    LLVMInitializeAVRTargetInfo();
    LLVMInitializeAVRTarget();
    LLVMInitializeAVRTargetMC();
}

void isa_mc_init_bpf(void) {
    LLVMInitializeBPFTargetInfo();
    LLVMInitializeBPFTarget();
    LLVMInitializeBPFTargetMC();
}

void isa_mc_init_hexagon(void) {
    LLVMInitializeHexagonTargetInfo();
    LLVMInitializeHexagonTarget();
    LLVMInitializeHexagonTargetMC();
}

void isa_mc_init_lanai(void) {
    LLVMInitializeLanaiTargetInfo();
    LLVMInitializeLanaiTarget();
    LLVMInitializeLanaiTargetMC();
}

void isa_mc_init_loongarch(void) {
    LLVMInitializeLoongArchTargetInfo();
    LLVMInitializeLoongArchTarget();
    LLVMInitializeLoongArchTargetMC();
}

void isa_mc_init_mips(void) {
    LLVMInitializeMipsTargetInfo();
    LLVMInitializeMipsTarget();
    LLVMInitializeMipsTargetMC();
}

void isa_mc_init_msp430(void) {
    LLVMInitializeMSP430TargetInfo();
    LLVMInitializeMSP430Target();
    LLVMInitializeMSP430TargetMC();
}

void isa_mc_init_nvptx(void) {
    LLVMInitializeNVPTXTargetInfo();
    LLVMInitializeNVPTXTarget();
    LLVMInitializeNVPTXTargetMC();
}

void isa_mc_init_powerpc(void) {
    LLVMInitializePowerPCTargetInfo();
    LLVMInitializePowerPCTarget();
    LLVMInitializePowerPCTargetMC();
}

void isa_mc_init_riscv(void) {
    LLVMInitializeRISCVTargetInfo();
    LLVMInitializeRISCVTarget();
    LLVMInitializeRISCVTargetMC();
}

void isa_mc_init_sparc(void) {
    LLVMInitializeSparcTargetInfo();
    LLVMInitializeSparcTarget();
    LLVMInitializeSparcTargetMC();
}

void isa_mc_init_spirv(void) {
    LLVMInitializeSPIRVTargetInfo();
    LLVMInitializeSPIRVTarget();
    LLVMInitializeSPIRVTargetMC();
}

void isa_mc_init_systemz(void) {
    LLVMInitializeSystemZTargetInfo();
    LLVMInitializeSystemZTarget();
    LLVMInitializeSystemZTargetMC();
}

void isa_mc_init_ve(void) {
    LLVMInitializeVETargetInfo();
    LLVMInitializeVETarget();
    LLVMInitializeVETargetMC();
}

void isa_mc_init_wasm(void) {
    LLVMInitializeWebAssemblyTargetInfo();
    LLVMInitializeWebAssemblyTarget();
    LLVMInitializeWebAssemblyTargetMC();
}

void isa_mc_init_x86(void) {
    LLVMInitializeX86TargetInfo();
    LLVMInitializeX86Target();
    LLVMInitializeX86TargetMC();
}

void isa_mc_init_xcore(void) {
    LLVMInitializeXCoreTargetInfo();
    LLVMInitializeXCoreTarget();
    LLVMInitializeXCoreTargetMC();
}

} // extern "C" — target init functions

//  MARK: Context 

struct IsaMcContext {
    std::string                      triple_str;
    std::string                      cpu_str;
    std::string                      features_str;
    std::unique_ptr<MCInstrInfo>     MII;
    std::unique_ptr<MCRegisterInfo>  MRI;
    std::unique_ptr<MCSubtargetInfo> STI;
    std::unique_ptr<MCAsmInfo>       MAI;
    std::unique_ptr<MCInstPrinter>   IP;   // nullptr if target has no printer
};

//  MARK: Implementation 

extern "C" {

IsaMcHandle isa_mc_open(const char* triple,
                          const char* cpu,
                          const char* features,
                          char*       err_buf,
                          unsigned    err_buf_len) {
    Triple TT(triple ? triple : "");
    std::string err;
    const Target* T = TargetRegistry::lookupTarget(TT, err);
    if (!T) {
        if (err_buf && err_buf_len)
            std::snprintf(err_buf, err_buf_len, "%s", err.c_str());
        return nullptr;
    }

    auto ctx          = new IsaMcContext;
    ctx->triple_str   = TT.str();
    ctx->cpu_str      = cpu      ? cpu      : "generic";
    ctx->features_str = features ? features : "";
    ctx->MII.reset(T->createMCInstrInfo());
    ctx->MRI.reset(T->createMCRegInfo(TT));
    ctx->STI.reset(T->createMCSubtargetInfo(TT,
                                             ctx->cpu_str,
                                             ctx->features_str));
    if (!ctx->MII || !ctx->MRI || !ctx->STI) {
        if (err_buf && err_buf_len)
            std::snprintf(err_buf, err_buf_len, "failed to create MC objects for '%s'", triple);
        delete ctx;
        return nullptr;
    }

    // MCInstPrinter for mnemonic lookup (syntax variant 0 = AT&T/default).
    // MAI is required by the printer but we don't use it for printing.
    MCTargetOptions opts;
    ctx->MAI.reset(T->createMCAsmInfo(*ctx->MRI, TT, opts));
    if (ctx->MAI) {
        ctx->IP.reset(T->createMCInstPrinter(TT, 0, *ctx->MAI,
                                              *ctx->MII, *ctx->MRI));
    }
    return ctx;
}

void isa_mc_close(IsaMcHandle h) { delete h; }

const char* isa_mc_triple   (IsaMcHandle h) { return h->triple_str.c_str();   }
const char* isa_mc_cpu      (IsaMcHandle h) { return h->cpu_str.c_str();      }
const char* isa_mc_features (IsaMcHandle h) { return h->features_str.c_str(); }

unsigned isa_mc_first_target_operand(void) { return MCOI::OPERAND_FIRST_TARGET; }

//  MARK: Opcodes 

unsigned isa_mc_num_opcodes(IsaMcHandle h) {
    return h->MII->getNumOpcodes();
}

const char* isa_mc_opcode_name(IsaMcHandle h, unsigned opc) {
    return h->MII->getName(opc).data();  // stable pointer into MII
}

const char* isa_mc_opcode_mnemonic(IsaMcHandle h, unsigned opc) {
    if (!h->IP) return "";
    MCInst inst;
    inst.setOpcode(opc);
    // getMnemonic only switches on opcode — operands not accessed.
    auto [mnemonic, _bits] = h->IP->getMnemonic(inst);
    return mnemonic ? mnemonic : "";
}

uint64_t isa_mc_tsflags(IsaMcHandle h, unsigned opc) {
    return h->MII->get(opc).TSFlags;
}

unsigned isa_mc_flags(IsaMcHandle h, unsigned opc) {
    const MCInstrDesc& D = h->MII->get(opc);
    unsigned f = 0;
    if (D.mayLoad())                    f |= ISA_MC_MAY_LOAD;
    if (D.mayStore())                   f |= ISA_MC_MAY_STORE;
    if (D.isCall())                     f |= ISA_MC_IS_CALL;
    if (D.isBranch())                   f |= ISA_MC_IS_BRANCH;
    if (D.isReturn())                   f |= ISA_MC_IS_RETURN;
    if (D.isTerminator())               f |= ISA_MC_IS_TERM;
    if (D.hasUnmodeledSideEffects())    f |= ISA_MC_UNMODELED;
    if (D.isBarrier())                  f |= ISA_MC_IS_BARRIER;
    if (D.isPseudo())                   f |= ISA_MC_IS_PSEUDO;
    if (D.isMetaInstruction())          f |= ISA_MC_IS_META;
    if (D.isCompare())                  f |= ISA_MC_IS_COMPARE;
    if (D.isTrap())                     f |= ISA_MC_IS_TRAP;
    if (D.mayRaiseFPException())        f |= ISA_MC_MAY_RAISE_FP_EXC;
    if (D.isConvergent())               f |= ISA_MC_IS_CONVERGENT;
    if (D.isIndirectBranch())           f |= ISA_MC_IS_INDIRECT_BR;
    if (D.hasOptionalDef())             f |= ISA_MC_HAS_OPT_DEF;
    if (D.hasDelaySlot())               f |= ISA_MC_HAS_DELAY_SLOT;
    if (D.isCommutable())               f |= ISA_MC_IS_COMMUTABLE;
    if (D.isMoveImmediate())            f |= ISA_MC_IS_MOVE_IMM;
    if (D.isAuthenticated())            f |= ISA_MC_IS_AUTHENTICAT;
    return f;
}

unsigned isa_mc_num_defs    (IsaMcHandle h, unsigned opc) { return h->MII->get(opc).getNumDefs();     }
unsigned isa_mc_num_operands(IsaMcHandle h, unsigned opc) { return h->MII->get(opc).getNumOperands(); }

//  MARK: Operands 

unsigned isa_mc_operand_type(IsaMcHandle h, unsigned opc, unsigned op_idx) {
    const MCInstrDesc& D = h->MII->get(opc);
    if (op_idx >= D.getNumOperands()) return 0;
    return D.operands()[op_idx].OperandType;
}

int isa_mc_operand_regclass(IsaMcHandle h, unsigned opc, unsigned op_idx) {
    const MCInstrDesc& D = h->MII->get(opc);
    if (op_idx >= D.getNumOperands()) return -1;
    return D.operands()[op_idx].RegClass;
}

uint64_t isa_mc_operand_constraints(IsaMcHandle h, unsigned opc, unsigned op_idx) {
    const MCInstrDesc& D = h->MII->get(opc);
    if (op_idx >= D.getNumOperands()) return 0;
    return D.operands()[op_idx].Constraints;
}

//  MARK: Implicit defs / uses 

unsigned isa_mc_num_implicit_defs(IsaMcHandle h, unsigned opc) {
    return (unsigned)h->MII->get(opc).implicit_defs().size();
}

const char* isa_mc_implicit_def_name(IsaMcHandle h, unsigned opc, unsigned idx) {
    auto arr = h->MII->get(opc).implicit_defs();
    if (idx >= arr.size()) return "";
    return h->MRI->getName(arr[idx]);
}

unsigned isa_mc_num_implicit_uses(IsaMcHandle h, unsigned opc) {
    return (unsigned)h->MII->get(opc).implicit_uses().size();
}

const char* isa_mc_implicit_use_name(IsaMcHandle h, unsigned opc, unsigned idx) {
    auto arr = h->MII->get(opc).implicit_uses();
    if (idx >= arr.size()) return "";
    return h->MRI->getName(arr[idx]);
}

//  MARK: Register classes 

unsigned isa_mc_num_regclasses(IsaMcHandle h) { return h->MRI->getNumRegClasses(); }

const char* isa_mc_regclass_name(IsaMcHandle h, unsigned rci) {
    const MCRegisterClass& rc = h->MRI->getRegClass(rci);
    return h->MRI->getRegClassName(&rc);
}

unsigned isa_mc_regclass_num_regs(IsaMcHandle h, unsigned rci) {
    return h->MRI->getRegClass(rci).getNumRegs();
}

const char* isa_mc_regclass_reg_name(IsaMcHandle h, unsigned rci, unsigned ri) {
    const MCRegisterClass& rc = h->MRI->getRegClass(rci);
    if (ri >= rc.getNumRegs()) return "";
    return h->MRI->getName(rc.getRegister(ri));
}

//  MARK: Lookup 

unsigned isa_mc_find_opcode(IsaMcHandle h, const char* name) {
    unsigned n = h->MII->getNumOpcodes();
    for (unsigned opc = 0; opc < n; ++opc) {
        if (std::strcmp(h->MII->getName(opc).data(), name) == 0)
            return opc;
    }
    return UINT32_MAX;
}

} // extern "C"
