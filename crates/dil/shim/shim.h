#ifndef DARK_DIL_SHIM
#define DARK_DIL_SHIM
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle — wraps MCInstrInfo + MCRegisterInfo + MCSubtargetInfo.
typedef struct IsaMcContext* IsaMcHandle;

// Instruction flags bit layout (returned by isa_mc_flags).
enum IsaMc {
    ISA_MC_MAY_LOAD   = (1u << 0),
    ISA_MC_MAY_STORE  = (1u << 1),
    ISA_MC_IS_CALL    = (1u << 2),
    ISA_MC_IS_BRANCH  = (1u << 3),
    ISA_MC_IS_RETURN  = (1u << 4),
    ISA_MC_IS_TERM    = (1u << 5),
    ISA_MC_UNMODELED  = (1u << 6),  // hasUnmodeledSideEffects
    ISA_MC_IS_BARRIER = (1u << 7),
    ISA_MC_IS_PSEUDO        = (1u << 8),   // isPseudo — no real encoding
    ISA_MC_IS_META          = (1u << 9),   // isMetaInstruction — PHI, KILL, DBG_VALUE, …
    // ── Side-effect / semantic flags ─────────────────────────────────────────
    ISA_MC_IS_COMPARE       = (1u << 10),  // writes condition flags (cmp, test, …)
    ISA_MC_IS_TRAP          = (1u << 11),  // trap / syscall / undefined
    ISA_MC_MAY_RAISE_FP_EXC = (1u << 12), // can raise IEEE FP exception
    ISA_MC_IS_CONVERGENT    = (1u << 13),  // GPU: cannot be moved across divergent branch
    ISA_MC_IS_INDIRECT_BR   = (1u << 14),  // indirect branch (jalr, br x, …)
    ISA_MC_HAS_OPT_DEF      = (1u << 15),  // has optional def (ARM S-bit → may write flags)
    ISA_MC_HAS_DELAY_SLOT   = (1u << 16),  // MIPS/SPARC delay slot
    ISA_MC_IS_COMMUTABLE    = (1u << 17),  // src operands can be swapped
    ISA_MC_IS_MOVE_IMM      = (1u << 18),  // pure immediate-to-register move
    ISA_MC_IS_AUTHENTICAT   = (1u << 19)   // ARM PAC authenticated instruction
};

void isa_mc_init_aarch64  (void);
void isa_mc_init_amdgpu   (void);
void isa_mc_init_arm      (void);
void isa_mc_init_avr      (void);
void isa_mc_init_bpf      (void);
void isa_mc_init_hexagon  (void);
void isa_mc_init_lanai    (void);
void isa_mc_init_loongarch(void);
void isa_mc_init_mips     (void);
void isa_mc_init_msp430   (void);
void isa_mc_init_nvptx    (void);
void isa_mc_init_powerpc  (void);
void isa_mc_init_riscv    (void);
void isa_mc_init_sparc    (void);
void isa_mc_init_spirv    (void);
void isa_mc_init_systemz  (void);
void isa_mc_init_ve       (void);
void isa_mc_init_wasm     (void);
void isa_mc_init_x86      (void);
void isa_mc_init_xcore    (void);

// MARK: Lifecycle

// Open an MC context for `triple` (e.g. "aarch64-unknown-linux-gnu").
// On failure returns NULL; error written to err_buf if non-NULL.
IsaMcHandle isa_mc_open(const char* triple,
                          const char* cpu,
                          const char* features,
                          char*       err_buf,
                          unsigned    err_buf_len);

void isa_mc_close(IsaMcHandle h);

// MARK: Target info --------------------------------------------------------------

const char* isa_mc_triple   (IsaMcHandle h);
const char* isa_mc_cpu      (IsaMcHandle h);  // CPU name used at open (e.g. "apple-m1")
const char* isa_mc_features (IsaMcHandle h);  // feature string used at open (e.g. "+neon,+sve")

// Value of MCOI::OPERAND_FIRST_TARGET - target-specific OperandTypes start here.
unsigned isa_mc_first_target_operand(void);

// MARK: Opcode

unsigned    isa_mc_num_opcodes      (IsaMcHandle h);
const char* isa_mc_opcode_name      (IsaMcHandle h, unsigned opc);
// Human-readable mnemonic via MCInstPrinter (e.g. "add", "ldr", "fadd").
// Returns "" if the target has no printer or the opcode is virtual/pseudo.
const char* isa_mc_opcode_mnemonic  (IsaMcHandle h, unsigned opc);
unsigned    isa_mc_flags            (IsaMcHandle h, unsigned opc);  // ISA_MC_* bits
// Target-specific flags from MCInstrDesc::TSFlags.
// Bit layout is arch-defined (see target's InstrFormats.td).
// Use to check which CPU feature/extension an instruction requires.
uint64_t    isa_mc_tsflags          (IsaMcHandle h, unsigned opc);
unsigned    isa_mc_num_defs    (IsaMcHandle h, unsigned opc);
unsigned    isa_mc_num_operands(IsaMcHandle h, unsigned opc);

// MARK: Operand

unsigned  isa_mc_operand_type       (IsaMcHandle h, unsigned opc, unsigned op_idx);
int       isa_mc_operand_regclass   (IsaMcHandle h, unsigned opc, unsigned op_idx); // -1 = none
uint64_t  isa_mc_operand_constraints(IsaMcHandle h, unsigned opc, unsigned op_idx);

// MARK: Implicit defs / uses (as physical register name strings)

unsigned    isa_mc_num_implicit_defs  (IsaMcHandle h, unsigned opc);
const char* isa_mc_implicit_def_name  (IsaMcHandle h, unsigned opc, unsigned idx);
unsigned    isa_mc_num_implicit_uses  (IsaMcHandle h, unsigned opc);
const char* isa_mc_implicit_use_name  (IsaMcHandle h, unsigned opc, unsigned idx);

// MARK: Register classes

unsigned    isa_mc_num_regclasses     (IsaMcHandle h);
const char* isa_mc_regclass_name      (IsaMcHandle h, unsigned rci);
unsigned    isa_mc_regclass_num_regs  (IsaMcHandle h, unsigned rci);
const char* isa_mc_regclass_reg_name  (IsaMcHandle h, unsigned rci, unsigned ri);

// MARK: Lookup

// Linear scan by name.  Returns UINT32_MAX if not found.
unsigned isa_mc_find_opcode(IsaMcHandle h, const char* name);

#ifdef __cplusplus
}
#endif

#endif // DARK_DIL_SHIM
