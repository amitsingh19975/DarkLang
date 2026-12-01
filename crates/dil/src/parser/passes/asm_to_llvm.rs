//! An `asm.block` for MLIR: `llvm.inline_asm`, which LLVM assembles (`convert`, the `asm` dialect's `mlir_convert`; the IR is not changed).
//!
//! ```text
//! %r = asm.block aarch64 ins(x0 = %a, gp64 $b = %b) outs(x0 : i64) clobbers(x9, memory) volatile {
//!     add x0, x0, $b
//! }
//!   =>  %r = llvm.inline_asm has_side_effects "add x0, x0, ${2}", "={x0},{x0},r,~{x9},~{memory}" %a, %b : (i64, i64) -> i64
//! ```
//!
//! Nothing is encoded here: LLVM's assembler does that, for every architecture it has one for. What this pass does is
//! write the body in the syntax LLVM takes and say what the block touches:
//!
//! - **syntax**: AArch64, RISC-V and the other GNU-style targets are written as they are. x86 is written in Intel syntax
//!   (what the dialect parses), which LLVM takes between `.intel_syntax noprefix` and `.att_syntax prefix`, so there is no AT&T conversion; a memory
//!   operand's `: i64` becomes the size keyword (`qword ptr [rbx + 8]`).
//! - **operands**: a fixed register is a constraint of that register (`{x0}` for an input, `={x0}` for an output) and the
//!   text names it. An output that shares no register with an input is early-clobber (`=&r`, `=&{x1}`): the body writes it
//!   while it may still read the inputs. A virtual register (`$a`) is a register LLVM chooses: constraint letter by class (`r`, `w`, `f`, `x`),
//!   and the text says `${n}`. Outputs are numbered first, then inputs; a virtual register bound in `ins` and `outs` is one
//!   tied operand.
//! - **clobbers** the block declares are written as they are (`~{x9}`, `~{memory}`); `cc`, `nzcv` and `eflags` become the flags
//!   register of the target. What the body writes is **inferred** and added (unless the block says `clobbers exact(...)`): from the
//!   instruction table, the first `num_defs` operands of each instruction, the base register of a write-back or post-indexed
//!   access, the implicit definitions (flags, `rdx:rax`), `memory` for a store, a call or an instruction the table does not know,
//!   and the link register for a call. An output register is not a clobber, and a write to a register that is only an input is
//!   reported (E188), since LLVM assumes inputs survive.
//! - **labels** a block defines are written `${:private}name${:uid}`: the target's private-label prefix (`L` on Mach-O, `.L` on ELF),
//!   which makes them local to the assembly (a conditional branch needs that on aarch64, and an external label is a fatal assembler
//!   error), and a unique number appended, so the block can be inlined or unrolled into one function twice; numeric labels (`1:`,
//!   `1b`) are local already.
//! - `volatile`, or neither `pure` nor `readonly`, is `has_side_effects`.
//!
//! A block with several outputs gets the struct `llvm.inline_asm` returns, taken apart by `llvm.extractvalue`. `spirv` and `wasm` have no LLVM inline assembly and are reported (E187). `ptx` and `amdgcn` blocks are device assembly: in a host function they are reported too, not handed to the host's backend.

use std::fmt::Write as _;

use dark_lang_common::index::Index as _;
use dark_lang_features::cpu::CpuArch;

use crate::parser::{
    cst::asm::AsmArchs,
    dialects::llvm::LlvmTypes,
    ir::{
        attr::AttrValue,
        context::Context,
        flags::OpFlags,
        ids::{OpId, TypeId},
        mlir::{MlirAttr, MlirEmit, MlirValue},
        module::Module,
        operands::{AsmMemTerm, AsmOperand},
    },
};

fn attr_of<'c>(module: &Module, ctx: &'c Context, op: OpId, key: &str) -> Option<&'c AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => ctx.get_attr(items.iter().find(|(k, _)| *k == key)?.1),
        _ => None,
    }
}

fn str_of(module: &Module, ctx: &Context, op: OpId, key: &str) -> Option<&'static str> {
    match attr_of(module, ctx, op, key)? {
        AttrValue::Str(s, _) => Some(module.get_string(*s)),
        _ => None,
    }
}

fn strings(module: &Module, ctx: &Context, op: OpId, key: &str) -> Vec<&'static str> {
    match attr_of(module, ctx, op, key) {
        Some(AttrValue::List(items, _)) => items
            .iter()
            .filter_map(|v| {
                if let AttrValue::Str(s, _) = v {
                    Some(module.get_string(*s))
                } else {
                    None
                }
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// `(register, class)` of each entry of `inputs` or `outputs`.
fn bindings(
    module: &Module,
    ctx: &Context,
    block: OpId,
    key: &str,
) -> Vec<(&'static str, Option<&'static str>)> {
    let Some(AttrValue::List(items, _)) = attr_of(module, ctx, block, key) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|entry| {
            let AttrValue::Dict(fields, _) = entry else {
                return None;
            };
            let get = |name: &str| -> Option<&'static str> {
                let k = module.attr_key(name);
                match ctx.get_attr(fields.iter().find(|(f, _)| *f == k)?.1)? {
                    AttrValue::Str(s, _) => Some(module.get_string(*s)),
                    _ => None,
                }
            };
            Some((get("reg")?, get("class")))
        })
        .collect()
}

/// The architecture's family, for the syntax and the constraint letters.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Style {
    /// `aarch64`, `arm`, `riscv64`, `powerpc`, `mips`, ...: GNU assembler syntax, written as it is.
    Gnu,
    /// `x86_64`: Intel syntax.
    Intel,
}

fn style(arch: &str) -> Result<Style, String> {
    match arch {
        "x86_64" | "x86" => Ok(Style::Intel),
        "spirv" => Err("SPIR-V has no LLVM inline assembly".into()),
        "wasm" | "wasm32" | "wasm64" => Err(
            "WebAssembly is a stack machine and has no LLVM inline assembly with registers".into(),
        ),
        _ => Ok(Style::Gnu),
    }
}

/// The architecture an `asm.block` names (empty when it names none).
pub(crate) fn arch_of(module: &Module, ctx: &Context, block: OpId) -> &'static str {
    str_of(module, ctx, block, "arch").unwrap_or("")
}

/// Device assembly (`ptx`, `amdgcn`) is for the device: written into a host function it would be handed to the host's backend,
/// which has no such registers (NVPTX's `f` is not a constraint of AArch64, and LLVM exits the process on it), so it is reported here.
pub(crate) fn host_can_assemble(module: &Module, arch: &str) -> Result<(), String> {
    let target = module.target.arch();
    if matches!(arch, "ptx" | "amdgcn") && !matches!(target, CpuArch::Nvptx64 | CpuArch::Amdgcn) {
        return Err(format!(
            "{arch}: this is device assembly and the code is for the host ({target:?}); put it in the body of a gpu kernel, which is compiled for the device"
        ));
    }
    Ok(())
}

/// The LLVM constraint letter of a register class.
fn class_letter(arch: &str, class: &str) -> Result<&'static str, String> {
    let c = class.to_ascii_lowercase();
    let general = c.starts_with("gp") || c.starts_with("gr") || c == "gpr";
    let float =
        c.starts_with("fp") || c.starts_with("fpr") || c.starts_with('v') || c.starts_with("simd");
    match arch {
        "aarch64" | "arm" => {
            if general {
                Ok("r")
            } else if float {
                Ok("w")
            } else {
                Err(format!("no constraint letter for the class `{class}`"))
            }
        }
        "riscv64" | "riscv32" => {
            if general {
                Ok("r")
            } else if c.starts_with("fp") || c.starts_with("fpr") {
                Ok("f")
            } else {
                Err(format!("no constraint letter for the class `{class}`"))
            }
        }
        // NVPTX: the letter is the width of the register (`r` 32 bits, `l` 64, `h` 16, `f` and `d` floats)
        "ptx" => match c.trim_start_matches(['b', 'u', 's', 'f']) {
            "32" if c.starts_with('f') => Ok("f"),
            "64" if c.starts_with('f') => Ok("d"),
            "32" => Ok("r"),
            "64" => Ok("l"),
            "16" => Ok("h"),
            _ => Err(format!("no constraint letter for the class `{class}` on ptx")),
        },
        // AMDGPU: `v` vector registers, `s` scalar ones
        "amdgcn" if c.starts_with("vgpr") => Ok("v"),
        "amdgcn" if c.starts_with("sgpr") => Ok("s"),
        "x86_64" | "x86" => match c.as_str() {
            "xmm" | "ymm" => Ok("x"),
            "zmm" => Ok("v"),
            _ if general => Ok("r"),
            _ => Err(format!("no constraint letter for the class `{class}`")),
        },
        _ if general => Ok("r"),
        _ => Err(format!(
            "no constraint letter for the class `{class}` on {arch}"
        )),
    }
}

/// A clobber in LLVM's spelling.
fn clobber(arch: &str, name: &str) -> String {
    match name {
        "memory" => "~{memory}".into(),
        "cc" | "flags" | "eflags" | "nzcv" => match arch {
            "x86_64" | "x86" => "~{flags}".into(),
            "aarch64" => "~{nzcv}".into(),
            "arm" => "~{cpsr}".into(),
            _ => "~{cc}".into(),
        },
        reg => format!("~{{{}}}", reg.split('.').next().unwrap_or(reg)),
    }
}

/// `$` is the operand marker of an LLVM asm string: a literal one is doubled.
fn escape(text: &str) -> String {
    text.replace('$', "$$")
}

fn size_keyword(
    module: &Module,
    ctx: &Context,
    ty: crate::parser::ir::ids::TypeId,
) -> Option<&'static str> {
    if !ty.is_valid() {
        return None;
    }
    Some(
        match crate::parser::ir::layout::layout_of(module, ctx, ty)?.size {
            1 => "byte ptr ",
            2 => "word ptr ",
            4 => "dword ptr ",
            8 => "qword ptr ",
            10 => "tbyte ptr ",
            16 => "xmmword ptr ",
            32 => "ymmword ptr ",
            64 => "zmmword ptr ",
            _ => return None,
        },
    )
}

/// An aarch64 alias (not in the table): how many leading operands it writes, and whether it writes the flags.
fn aarch64_alias(mnemonic: &str) -> Option<(usize, bool)> {
    Some(match mnemonic {
        "mov" | "mvn" | "neg" | "mul" | "mneg" | "smull" | "umull" | "smnegl" | "umnegl"
        | "cset" | "csetm" | "cinc" | "cinv" | "cneg" | "lsl" | "lsr" | "asr" | "ror" | "sxtb"
        | "sxth" | "sxtw" | "uxtb" | "uxth" | "ubfx" | "sbfx" | "ubfiz" | "sbfiz" | "bfi"
        | "bfxil" | "bfc" => (1, false),
        "negs" | "ngcs" => (1, true),
        "ngc" => (1, false),
        "cmp" | "cmn" | "tst" => (0, true),
        "nop" | "yield" | "wfe" | "wfi" | "sev" | "sevl" => (0, false),
        _ => return None,
    })
}

/// Whether an aarch64 alias is guaranteed pure (no synchronization/wait/hint side effects).
fn is_pure_aarch64_alias(mnemonic: &str) -> bool {
    aarch64_alias(mnemonic).is_some()
        && !matches!(mnemonic, "yield" | "wfe" | "wfi" | "sev" | "sevl")
}

/// Flags on an `asm.inst` or `asm.block` that disqualify it from `pure` functions.
pub(crate) const ASM_IMPURE_FLAGS: OpFlags = OpFlags::MAY_STORE
    .union(OpFlags::CALL)
    .union(OpFlags::RETURN)
    .union(OpFlags::NORETURN)
    .union(OpFlags::MAY_TRAP)
    .union(OpFlags::INDIRECT_BRANCH);

/// Flags on an `asm.block` that require Layer 3 subprocess isolation (any memory access or
/// control-flow/trap/syscall effect; pure register-only blocks stay in-process).
pub(crate) const ASM_SUBPROCESS_FLAGS: OpFlags = ASM_IMPURE_FLAGS.union(OpFlags::MAY_LOAD);

/// Flags propagated from child `asm.inst` / `asm.raw` / `asm.directive` ops onto the enclosing
/// `asm.block`. Excludes `TERMINATOR` / `BRANCH` (so SSA CFG verification does not treat
/// `asm.block` as an SSA block terminator) and `WRITES_FLAGS` / `MAY_RAISE_FP_EXC` (internal to
/// the inline assembly boundary).
const ASM_BLOCK_PROPAGATED: OpFlags = ASM_SUBPROCESS_FLAGS;

/// Checks `asm.block`-level modifiers (`volatile`, `clobbers(memory)`) and returns their flags.
pub(crate) fn asm_block_header_flags(module: &Module, ctx: &Context, block: OpId) -> OpFlags {
    let mut flags = OpFlags::empty();
    if attr_of(module, ctx, block, "volatile").is_some() {
        flags |= OpFlags::MAY_TRAP;
    }
    if strings(module, ctx, block, "clobbers")
        .iter()
        .any(|c| c.eq_ignore_ascii_case("memory"))
    {
        flags |= OpFlags::MAY_STORE;
    }
    flags
}

/// Human-readable reason an `asm.block` header is impure, for diagnostics.
pub(crate) fn asm_block_header_impure_label(
    module: &Module,
    ctx: &Context,
    block: OpId,
) -> &'static str {
    if attr_of(module, ctx, block, "volatile").is_some() {
        "asm.block(volatile)"
    } else if strings(module, ctx, block, "clobbers")
        .iter()
        .any(|c| c.eq_ignore_ascii_case("memory"))
    {
        "asm.block(clobbers:memory)"
    } else {
        "asm.block"
    }
}

fn is_stack_pointer(arch: &str, reg: &str) -> bool {
    let base = reg.split('.').next().unwrap_or(reg);
    base.eq_ignore_ascii_case("sp")
        || base.eq_ignore_ascii_case("wsp")
        || base.eq_ignore_ascii_case("rsp")
        || base.eq_ignore_ascii_case("esp")
        || (arch.starts_with("riscv") && base.eq_ignore_ascii_case("x2"))
}

fn lookup_isa_forms<'a>(
    module: &Module,
    isa: &'a dark_lang_isa::Isa<'static>,
    mnemonic: &str,
    ops: &[AsmOperand],
) -> &'a [usize] {
    let arrangement = ops.iter().find_map(|o| match o {
        AsmOperand::Reg(id, _) => module
            .get_ident(*id)
            .split_once('.')
            .map(|(_, a)| a.to_ascii_lowercase()),
        AsmOperand::RegList(regs) => regs.first().and_then(|(id, _)| {
            module
                .get_ident(*id)
                .split_once('.')
                .map(|(_, a)| a.to_ascii_lowercase())
        }),
        _ => None,
    });
    if let Some(arr) = arrangement {
        let with_arr = format!("{mnemonic}.{arr}");
        let forms = isa.forms(&with_arr);
        if !forms.is_empty() {
            return forms;
        }
    }
    let forms = isa.forms(mnemonic);
    if !forms.is_empty() {
        return forms;
    }
    if let Some((base, _)) = mnemonic.split_once('.') {
        let forms = isa.forms(base);
        if !forms.is_empty() {
            return forms;
        }
    }
    &[]
}

fn classes_overlap(isa: &dark_lang_isa::Isa<'static>, a: usize, b: usize) -> bool {
    if a == b {
        return true;
    }
    let Some(ca) = isa.reg_classes.get(a) else {
        return false;
    };
    ca.regs.iter().any(|r| isa.is_reg_in_class(r, b))
}

fn operand_fits_form_op(
    module: &Module,
    isa: &dark_lang_isa::Isa<'static>,
    isa_arch: &crate::parser::dialects::asm::arch::IsaArch,
    virtuals: &[(&'static str, usize)],
    operand: &AsmOperand,
    fo: &dark_lang_isa::Operand,
) -> bool {
    use dark_lang_isa::optype;
    match operand {
        AsmOperand::Reg(r, _) => {
            let name = module.get_ident(*r);
            if matches!(
                fo.ty,
                optype::MEMORY
                    | optype::IMMEDIATE
                    | optype::FPIMM
                    | optype::LABEL
                    | optype::PCREL
                    | optype::SYSREG
                    | optype::BARRIER
                    | optype::CONDCODE
                    | optype::PREFETCH
            ) {
                return false;
            }
            match fo.reg_class() {
                Some(class) => {
                    if let Some((_, declared)) = virtuals.iter().find(|(v, _)| *v == name) {
                        classes_overlap(isa, *declared, class)
                    } else if name.starts_with('$') {
                        fo.ty == optype::REGISTER || fo.ty == optype::PREDICATE
                    } else if isa.is_valid_reg(name) {
                        isa.is_reg_in_class(name, class)
                    } else if isa_arch.is_register(name) {
                        // ABI alias register (`a0`, `lr`, `fp`, etc.) not listed by the blob.
                        fo.ty == optype::REGISTER
                    } else {
                        false
                    }
                }
                None => true,
            }
        }
        AsmOperand::RegList(_) => fo.ty == optype::VECLIST,
        AsmOperand::Mem(_) => fo.ty == optype::MEMORY,
        AsmOperand::Imm { .. } | AsmOperand::Real { .. } | AsmOperand::Str(..) => {
            matches!(
                fo.ty,
                optype::IMMEDIATE | optype::FPIMM | optype::INDEX | optype::UNKNOWN
            )
        }
        AsmOperand::Label(..) | AsmOperand::SymbolRef(..) => {
            matches!(
                fo.ty,
                optype::LABEL | optype::PCREL | optype::TARGET | optype::IMMEDIATE | optype::UNKNOWN
            )
        }
        AsmOperand::Shift { .. } => {
            matches!(
                fo.ty,
                optype::SHIFT | optype::EXTEND | optype::IMMEDIATE | optype::UNKNOWN
            )
        }
        AsmOperand::SymbolicImm(_) => {
            !matches!(fo.ty, optype::MEMORY | optype::REGISTER | optype::VECLIST)
        }
    }
}

fn block_virtual_classes(
    module: &Module,
    ctx: &Context,
    block: OpId,
    isa_arch: &crate::parser::dialects::asm::arch::IsaArch,
) -> Vec<(&'static str, usize)> {
    let isa = isa_arch.isa();
    let mut virtuals = Vec::new();
    for key in ["inputs", "outputs"] {
        for (reg, class) in bindings(module, ctx, block, key) {
            if !reg.starts_with('$') || virtuals.iter().any(|(v, _)| *v == reg) {
                continue;
            }
            if let Some(idx) = class
                .and_then(|w| isa_arch.blob_class(w))
                .and_then(|c| isa.reg_class_index(c))
            {
                virtuals.push((reg, idx));
            }
        }
    }
    virtuals
}

fn block_defined_labels(module: &Module, ctx: &Context, block: OpId) -> Vec<&'static str> {
    let mut labels = Vec::new();
    for &region in &module.op(block).regions {
        for &b in &module.region(region).blocks {
            for op in module.block_ops(b) {
                if module.get_string(module.op(op).name) == "asm.label"
                    && let Some(name) = str_of(module, ctx, op, "name")
                {
                    labels.push(name);
                }
            }
        }
    }
    labels
}

fn is_local_label_ref(target: &str, defined: &[&str]) -> bool {
    if defined.contains(&target) {
        return true;
    }
    // Numeric directional local label reference (`1f`, `1b`, etc.)
    if target.len() >= 2
        && matches!(target.as_bytes().last(), Some(b'f' | b'b' | b'F' | b'B'))
        && target[..target.len() - 1]
            .bytes()
            .all(|c| c.is_ascii_digit())
    {
        return defined.contains(&&target[..target.len() - 1]);
    }
    false
}

fn analyze_inst_flags(
    module: &Module,
    ctx: &Context,
    arch: &str,
    isa_arch: Option<&crate::parser::dialects::asm::arch::IsaArch>,
    virtuals: &[(&'static str, usize)],
    defined_labels: &[&str],
    inst: OpId,
) -> OpFlags {
    use dark_lang_isa::flags;

    let mut out = OpFlags::empty();

    // `lock` prefix on x86 turns an instruction into an atomic RMW memory mutation.
    if strings(module, ctx, inst, "prefixes")
        .iter()
        .any(|p| p.eq_ignore_ascii_case("lock"))
    {
        out |= OpFlags::MAY_LOAD | OpFlags::MAY_STORE | OpFlags::MAY_TRAP;
    }

    let Some(mnemonic) = str_of(module, ctx, inst, "mnemonic") else {
        return out | OpFlags::MAY_TRAP;
    };
    let mnemonic = mnemonic.to_ascii_lowercase();
    let payload = module.op(inst).payload;
    let ops: &[AsmOperand] = if payload.is_valid() {
        module
            .asm_operands
            .get(payload.to_u32s().0 as usize)
            .map_or(&[], |b| &b[..])
    } else {
        &[]
    };

    let Some(isa_arch) = isa_arch else {
        return out | OpFlags::MAY_TRAP;
    };
    let isa = isa_arch.isa();
    let all_forms = lookup_isa_forms(module, isa, &mnemonic, ops);

    if all_forms.is_empty() {
        if arch == "aarch64" && is_pure_aarch64_alias(&mnemonic) {
            let (defs, writes_flags) = aarch64_alias(&mnemonic).expect("checked");
            if writes_flags {
                out |= OpFlags::WRITES_FLAGS;
            }
            if ops.iter().take(defs).any(|o| match o {
                AsmOperand::Reg(r, _) => is_stack_pointer(arch, module.get_ident(*r)),
                _ => false,
            }) {
                out |= OpFlags::MAY_TRAP;
            }
            if !out.intersects(ASM_IMPURE_FLAGS) {
                out |= OpFlags::PURE;
            }
            return out;
        }
        return out | OpFlags::MAY_TRAP;
    }

    let match_slice = |slice: &[AsmOperand]| -> Vec<usize> {
        all_forms
            .iter()
            .copied()
            .filter(|&f| {
                let form = &isa.instrs[f];
                if form.operands.len() == slice.len() {
                    return slice.iter().zip(&form.operands).all(|(o, fo)| {
                        operand_fits_form_op(module, isa, isa_arch, virtuals, o, fo)
                    });
                }
                // Two-address tied forms (e.g. x86 `ADD64rr`: `$dst = ADD64rr $src1, $src2` where
                // `$dst` and `$src1` are the same single operand in assembly text).
                if form.operands.len() == slice.len() + 1
                    && !slice.is_empty()
                    && form.operands[0].is_def()
                    && !form.operands[1].is_def()
                {
                    return operand_fits_form_op(
                        module,
                        isa,
                        isa_arch,
                        virtuals,
                        &slice[0],
                        &form.operands[0],
                    ) && operand_fits_form_op(
                        module,
                        isa,
                        isa_arch,
                        virtuals,
                        &slice[0],
                        &form.operands[1],
                    ) && slice[1..].iter().zip(&form.operands[2..]).all(|(o, fo)| {
                        operand_fits_form_op(module, isa, isa_arch, virtuals, o, fo)
                    });
                }
                false
            })
            .collect()
    };

    let mut matched = match_slice(ops);
    if matched.is_empty() && ops.iter().any(|o| matches!(o, AsmOperand::Shift { .. })) {
        let no_shift: Vec<AsmOperand> = ops
            .iter()
            .filter(|o| !matches!(o, AsmOperand::Shift { .. }))
            .cloned()
            .collect();
        matched = match_slice(&no_shift);
    }
    let fitting: &[usize] = if matched.is_empty() {
        all_forms
    } else {
        &matched
    };

    let x86 = matches!(arch, "x86_64" | "x86");
    let mut defs = 0usize;
    let mut checked_any = false;

    for &f in fitting {
        let ins = &isa.instrs[f];
        if x86
            && ["_NF", "_ND", "_EVEX", "_REX2"]
                .iter()
                .any(|t| ins.name.contains(t))
        {
            continue;
        }
        checked_any = true;
        defs = defs.max(usize::from(ins.num_defs));
        if ins.may_load() {
            out |= OpFlags::MAY_LOAD;
        }
        if ins.may_store() {
            out |= OpFlags::MAY_STORE;
        }
        if ins.is_call() {
            out |= OpFlags::CALL;
        }
        if ins.is_branch() {
            out |= OpFlags::BRANCH;
        }
        if ins.has(flags::IS_RETURN) {
            out |= OpFlags::RETURN | OpFlags::NORETURN;
        }
        if ins.is_terminator() {
            out |= OpFlags::TERMINATOR;
            if !ins.is_branch() {
                out |= OpFlags::NORETURN;
            }
        }
        if ins.has(flags::IS_INDIRECT_BR) {
            out |= OpFlags::INDIRECT_BRANCH;
        }
        if ins.writes_flags() {
            out |= OpFlags::WRITES_FLAGS;
        }
        if ins.has(flags::MAY_RAISE_FP_EXC) {
            out |= OpFlags::MAY_RAISE_FP_EXC;
        }
        if ins.has(flags::IS_TRAP) {
            out |= OpFlags::MAY_TRAP | OpFlags::NORETURN;
        }
        // Note: in LLVM MCInstrDesc, `IS_BARRIER` means "control flow does not fall through"
        // (unconditional branches like AArch64 `B` and x86 `JMP` carry `IS_BARRIER | IS_BRANCH`),
        // while memory fences (`dmb`, `mfence`, etc.) carry `UNMODELED`. So `IS_BARRIER` is only
        // impure on non-branch instructions.
        if ins.has(flags::UNMODELED) || (ins.has(flags::IS_BARRIER) && !ins.is_branch()) {
            out |= OpFlags::MAY_TRAP;
        }
        if ins
            .implicit_defs
            .iter()
            .any(|r| is_stack_pointer(arch, r))
        {
            out |= OpFlags::MAY_TRAP;
        }
    }

    if !checked_any {
        return out | OpFlags::MAY_TRAP;
    }

    // Writing the stack pointer directly corrupts the enclosing frame.
    if ops.iter().take(defs).any(|o| match o {
        AsmOperand::Reg(r, _) => is_stack_pointer(arch, module.get_ident(*r)),
        _ => false,
    }) {
        out |= OpFlags::MAY_TRAP;
    }

    // Branches are pure only when they stay within the enclosing `asm.block`.
    if out.contains(OpFlags::BRANCH) {
        let mut saw_target = false;
        for o in ops {
            match o {
                AsmOperand::SymbolRef(_) => {
                    out |= OpFlags::MAY_TRAP;
                }
                AsmOperand::Label(id, _) => {
                    saw_target = true;
                    if !is_local_label_ref(module.get_ident(*id), defined_labels) {
                        out |= OpFlags::MAY_TRAP;
                    }
                }
                _ => {}
            }
        }
        if !saw_target {
            out |= OpFlags::MAY_TRAP;
        }
    }

    if !out.intersects(ASM_IMPURE_FLAGS) {
        out |= OpFlags::PURE;
    }
    out
}

/// Computes ISA-derived [`OpFlags`] once for every op inside `block` (`asm.inst`, `asm.label`,
/// `asm.raw`, `asm.directive`) and stamps both the children and the aggregated flags (including
/// [`OpFlags::PURE`], [`OpFlags::MAY_LOAD`], [`OpFlags::MAY_STORE`], [`OpFlags::CALL`],
/// [`OpFlags::RETURN`], [`OpFlags::NORETURN`], [`OpFlags::MAY_TRAP`], [`OpFlags::INDIRECT_BRANCH`])
/// onto `block` so downstream passes (`verify-purity`, `purity`, `isolate`, DCE) reuse them in O(1).
pub(crate) fn stamp_asm_block_flags(ctx: &Context, module: &mut Module, block: OpId) -> OpFlags {
    let mut block_flags = asm_block_header_flags(module, ctx, block);
    let arch = str_of(module, ctx, block, "arch");
    let found = arch.and_then(|a| ctx.extension::<AsmArchs>().get(a));
    let isa_arch = found.as_ref().and_then(|a| a.isa_arch());
    let virtuals = isa_arch
        .map(|a| block_virtual_classes(module, ctx, block, a))
        .unwrap_or_default();
    let labels = block_defined_labels(module, ctx, block);
    let regions = module.op(block).regions.clone();

    let mut child_updates: Vec<(OpId, OpFlags)> = Vec::new();
    for region in regions {
        let blocks = module.region(region).blocks.clone();
        for b in blocks {
            for op in module.block_ops(b) {
                let flags = match module.get_string(module.op(op).name) {
                    "asm.label" => OpFlags::PURE,
                    "asm.inst" => match arch {
                        Some(a) => {
                            analyze_inst_flags(module, ctx, a, isa_arch, &virtuals, &labels, op)
                        }
                        None => OpFlags::MAY_TRAP,
                    },
                    // `asm.raw`, `asm.directive`, or anything else cannot be verified pure.
                    _ => OpFlags::MAY_LOAD | OpFlags::MAY_STORE | OpFlags::MAY_TRAP,
                };
                block_flags |= flags & ASM_BLOCK_PROPAGATED;
                child_updates.push((op, flags));
            }
        }
    }

    if arch.is_none() {
        block_flags |= OpFlags::MAY_TRAP;
    }
    if !block_flags.intersects(ASM_IMPURE_FLAGS) {
        block_flags |= OpFlags::PURE;
    }

    for (op, flags) in child_updates {
        module.op_mut(op).flags = flags;
    }
    module.op_mut(block).flags = block_flags;
    block_flags
}

/// Returns the mnemonic of an `asm.inst`, for diagnostic reporting.
pub(crate) fn asm_inst_mnemonic(module: &Module, ctx: &Context, inst: OpId) -> Option<&'static str> {
    str_of(module, ctx, inst, "mnemonic")
}

/// A register as a clobber names it: no arrangement, and the whole register for AArch64's narrower spellings (`w3` is `x3`,
/// `d8` is `v8`). `None` for what is not a clobber: the zero registers and the stack pointer.
fn clobber_name(arch: &str, reg: &str) -> Option<String> {
    let r = reg.split('.').next().unwrap_or(reg).to_ascii_lowercase();
    if matches!(
        r.as_str(),
        "xzr" | "wzr" | "zero" | "sp" | "wsp" | "rsp" | "esp" | "rip"
    ) {
        return None;
    }
    if arch == "aarch64" {
        let (head, tail) = r.split_at(1.min(r.len()));
        if tail.chars().all(|c| c.is_ascii_digit()) && !tail.is_empty() {
            return Some(match head {
                "w" => format!("x{tail}"),
                "b" | "h" | "s" | "d" | "q" => format!("v{tail}"),
                _ => r,
            });
        }
    }
    Some(r)
}

/// The registers a body writes, what it does to memory, and whether it writes a register that is only an input.
struct Inferred {
    regs: Vec<String>,
    memory: bool,
}

fn infer(
    module: &Module,
    ctx: &Context,
    isa: Option<&dark_lang_isa::Isa<'static>>,
    arch: &str,
    region: crate::parser::ir::ids::RegionId,
) -> Inferred {
    let mut out = Inferred {
        regs: Vec::new(),
        memory: false,
    };
    let add = |out: &mut Inferred, reg: &str| {
        if let Some(n) = clobber_name(arch, reg) {
            if !out.regs.contains(&n) {
                out.regs.push(n);
            }
        }
    };
    let link = match arch {
        "aarch64" => Some("x30"),
        "riscv64" | "riscv32" => Some("ra"),
        "arm" => Some("lr"),
        _ => None,
    };
    for &b in &module.region(region).blocks {
        for op in module.block_ops(b) {
            match module.get_string(module.op(op).name) {
                // words and directives: nothing is known of what they do
                "asm.raw" | "asm.directive" => out.memory = true,
                "asm.inst" => {
                    let mnemonic = str_of(module, ctx, op, "mnemonic")
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let payload = module.op(op).payload;
                    let ops: &[AsmOperand] = if payload.is_valid() {
                        module
                            .asm_operands
                            .get(payload.to_u32s().0 as usize)
                            .map_or(&[], |b| &b[..])
                    } else {
                        &[]
                    };
                    let forms = isa.map(|i| i.forms(&mnemonic)).unwrap_or(&[]);
                    // the write-back forms (`STRXpre`, `LDPXpost`) list the base register as a destination: only when the text writes back
                    let writes_back = ops.iter().enumerate().any(|(i, o)| match o {
                        AsmOperand::Mem(m) => {
                            m.writeback
                                || (m.terms.len() == 1
                                    && matches!(
                                        ops.get(i + 1),
                                        Some(AsmOperand::Imm { .. } | AsmOperand::Reg(..))
                                    ))
                        }
                        _ => false,
                    });
                    // forms that take these registers: where the text has the shape of a form (x86 `mul rbx`, `add rax, rbx`), the form
                    // whose operand classes hold the written registers, so `mul rbx` is the 64 bit one and not also `al`, `ax`, `eax`
                    let fitting: Vec<usize> = match isa {
                        Some(isa) => {
                            let fits = |f: usize| {
                                let form = &isa.instrs[f];
                                form.operands.len() == ops.len()
                                    && ops.iter().zip(&form.operands).all(|(o, fo)| {
                                        match (o, fo.reg_class()) {
                                            (AsmOperand::Reg(r, _), Some(class)) => {
                                                isa.is_reg_in_class(module.get_ident(*r), class)
                                            }
                                            (AsmOperand::Reg(..), None) => {
                                                fo.ty != dark_lang_isa::optype::MEMORY as u8
                                            }
                                            (AsmOperand::Mem(_), _) => {
                                                fo.ty == dark_lang_isa::optype::MEMORY as u8
                                            }
                                            _ => true,
                                        }
                                    })
                            };
                            let matched: Vec<usize> =
                                forms.iter().copied().filter(|&f| fits(f)).collect();
                            if matched.is_empty() {
                                forms.to_vec()
                            } else {
                                matched
                            }
                        }
                        None => Vec::new(),
                    };
                    let forms = &fitting[..];
                    let (mut defs, mut flags, known) = (0usize, false, !forms.is_empty());
                    let mut implicit: Vec<&str> = Vec::new();
                    for &f in forms {
                        let ins = &isa.expect("forms came from it").instrs[f];
                        if !writes_back && (ins.name.ends_with("pre") || ins.name.ends_with("post"))
                        {
                            continue;
                        }
                        // the APX variants of x86 (`_NF` has no flags, `_ND` a new destination, `_EVEX`, `_REX2` other encodings)
                        let x86 = matches!(arch, "x86_64" | "x86");
                        if x86
                            && ["_NF", "_ND", "_EVEX", "_REX2"]
                                .iter()
                                .any(|t| ins.name.contains(t))
                        {
                            continue;
                        }
                        defs = defs.max(usize::from(ins.num_defs));
                        out.memory |= ins.may_store();
                        if ins.is_call() {
                            out.memory = true;
                            if let Some(l) = link {
                                add(&mut out, l);
                            }
                        }
                        implicit.extend(ins.implicit_defs.iter().copied());
                    }
                    if !known {
                        if let (true, Some((n, f))) = (arch == "aarch64", aarch64_alias(&mnemonic))
                        {
                            (defs, flags) = (n, f);
                        } else {
                            // not in the table: the destination is first by convention, and nothing can be said of memory
                            (defs, out.memory) = (1, true);
                        }
                    }
                    if flags {
                        add(&mut out, "nzcv");
                    }
                    for r in implicit {
                        let lower = r.to_ascii_lowercase();
                        if !matches!(lower.as_str(), "fpsr" | "fpcr" | "fpscr" | "mxcsr") {
                            add(&mut out, &lower);
                        }
                    }
                    // the destinations: the leading operands
                    for operand in ops.iter().take(defs) {
                        match operand {
                            AsmOperand::Reg(r, _) => add(&mut out, module.get_ident(*r)),
                            AsmOperand::RegList(rs) => rs
                                .iter()
                                .for_each(|(r, _)| add(&mut out, module.get_ident(*r))),
                            _ => {}
                        }
                    }
                    // a write-back (`[x1, #8]!`) or post-indexed (`[x1], #8`) access moves its base register
                    for (i, operand) in ops.iter().enumerate() {
                        if let AsmOperand::Mem(m) = operand {
                            let post = m.terms.len() == 1
                                && matches!(
                                    ops.get(i + 1),
                                    Some(AsmOperand::Imm { .. } | AsmOperand::Reg(..))
                                );
                            if m.writeback || post {
                                if let Some(AsmMemTerm::Reg { name, .. }) = m.terms.first() {
                                    add(&mut out, module.get_ident(*name));
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    out
}

struct Emitter<'a> {
    module: &'a Module,
    ctx: &'a Context,
    style: Style,
    /// virtual register name (`$a`) to its operand number
    virtuals: Vec<(&'static str, usize)>,
    /// labels the block defines
    labels: Vec<&'static str>,
}

impl Emitter<'_> {
    fn reg(&self, name: &'static str) -> String {
        match self.virtuals.iter().find(|(v, _)| {
            name.starts_with(*v) && (name.len() == v.len() || name.as_bytes()[v.len()] == b'.')
        }) {
            Some((v, n)) => format!("${{{n}}}{}", &name[v.len()..]),
            None => escape(name),
        }
    }

    fn label(&self, name: &'static str) -> String {
        if self.labels.contains(&name) {
            format!("${{:private}}{}${{:uid}}", escape(name))
        } else {
            escape(name)
        }
    }

    fn int(&self, id: dark_lang_common::value_store::IntId, neg: bool) -> Result<String, String> {
        let v = self
            .module
            .get_int(id)
            .ok_or("an immediate that is not an integer")?;
        Ok(if neg { format!("-{v}") } else { v.to_string() })
    }

    fn operand(&self, operand: &AsmOperand) -> Result<String, String> {
        let m = self.module;
        Ok(match operand {
            AsmOperand::Reg(name, _) => self.reg(m.get_ident(*name)),
            AsmOperand::RegList(regs) => format!(
                "{{{}}}",
                regs.iter()
                    .map(|(r, _)| self.reg(m.get_ident(*r)))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            AsmOperand::Imm { id, neg, hash, .. } => {
                format!("{}{}", if *hash { "#" } else { "" }, self.int(*id, *neg)?)
            }
            AsmOperand::Shift {
                kind, amount, hash, ..
            } => match amount {
                Some(a) => format!(
                    "{} {}{}",
                    m.get_ident(*kind),
                    if *hash { "#" } else { "" },
                    self.int(*a, false)?
                ),
                None => m.get_ident(*kind).to_owned(),
            },
            AsmOperand::Label(name, _) => self.label(m.get_ident(*name)),
            AsmOperand::SymbolicImm(name) => escape(m.get_ident(*name)),
            AsmOperand::SymbolRef(path) => escape(
                &path
                    .iter()
                    .map(|(p, _)| m.get_ident(*p))
                    .collect::<Vec<_>>()
                    .join("::"),
            ),
            AsmOperand::Str(s, _) => format!("\"{}\"", escape(m.get_string(*s))),
            AsmOperand::Real { .. } => return Err("a floating-point immediate".into()),
            AsmOperand::Mem(mem) => self.mem(mem)?,
        })
    }

    fn mem(&self, mem: &crate::parser::ir::operands::AsmMem) -> Result<String, String> {
        let m = self.module;
        let term = |t: &AsmMemTerm, first: bool| -> Result<String, String> {
            let (sign, body) = match t {
                AsmMemTerm::Reg { name, neg, .. } => (*neg, self.reg(m.get_ident(*name))),
                AsmMemTerm::Imm {
                    value, neg, hash, ..
                } => (
                    *neg,
                    format!(
                        "{}{}",
                        if *hash { "#" } else { "" },
                        self.int(*value, false)?
                    ),
                ),
                AsmMemTerm::Symbol { name, .. } => (false, self.label(m.get_ident(*name))),
                AsmMemTerm::Scaled { reg, scale, .. } => (
                    false,
                    format!(
                        "{}*{}",
                        self.reg(m.get_ident(*reg)),
                        self.int(*scale, false)?
                    ),
                ),
                AsmMemTerm::Shift {
                    kind, amount, hash, ..
                } => (
                    false,
                    match amount {
                        Some(a) => format!(
                            "{} {}{}",
                            m.get_ident(*kind),
                            if *hash { "#" } else { "" },
                            self.int(*a, false)?
                        ),
                        None => m.get_ident(*kind).to_owned(),
                    },
                ),
            };
            Ok(match (self.style, first) {
                (Style::Intel, true) => {
                    if sign {
                        format!("-{body}")
                    } else {
                        body
                    }
                }
                (Style::Intel, false) => format!(" {} {body}", if sign { '-' } else { '+' }),
                (Style::Gnu, true) => {
                    if sign {
                        format!("-{body}")
                    } else {
                        body
                    }
                }
                (Style::Gnu, false) => format!(", {}{body}", if sign { "-" } else { "" }),
            })
        };
        let mut inner = String::new();
        if mem.disp_form {
            // `8(a1)`: the displacement, then the base in parentheses
            let [disp, base] = &mem.terms[..] else {
                return Err(
                    "a displacement-form memory operand needs a displacement and a base".into(),
                );
            };
            let d = term(disp, true)?;
            let b = term(base, true)?;
            return Ok(format!("{d}({b})"));
        }
        for (i, t) in mem.terms.iter().enumerate() {
            inner += &term(t, i == 0)?;
        }
        Ok(match self.style {
            Style::Intel => format!(
                "{}[{inner}]",
                size_keyword(self.module, self.ctx, mem.ty).unwrap_or("")
            ),
            Style::Gnu => format!("[{inner}]{}", if mem.writeback { "!" } else { "" }),
        })
    }
}

/// What a block becomes: the asm string, the constraint string and the flags.
struct Lowered {
    warnings: Vec<String>,
    text: String,
    constraints: String,
    side_effects: bool,
}

fn lower_block(
    module: &Module,
    ctx: &Context,
    isa: Option<&dark_lang_isa::Isa<'static>>,
    block: OpId,
) -> Result<Lowered, String> {
    let arch = str_of(module, ctx, block, "arch").ok_or("the block names no architecture")?;
    let style = style(arch)?;
    let ins = bindings(module, ctx, block, "inputs");
    let outs = bindings(module, ctx, block, "outputs");

    // operand numbers: outputs first, then inputs; a virtual register bound twice is one tied operand
    let mut virtuals: Vec<(&'static str, usize)> = Vec::new();
    let mut constraints: Vec<String> = Vec::new();
    // an output is written while the body may still read an input, so it must not share a register with one (`=&`), except
    // where the sharing is the point: a virtual register bound in `ins` and `outs` (tied), and a fixed register that is also an input
    let early = |reg: &str| -> &'static str {
        let shared = if reg.starts_with('$') {
            ins.iter().any(|(r, _)| *r == reg)
        } else {
            ins.iter().any(|(r, _)| r == &reg)
        };
        if shared { "" } else { "&" }
    };
    for (i, (reg, class)) in outs.iter().enumerate() {
        if reg.starts_with('$') {
            let letter = class_letter(
                arch,
                class.ok_or_else(|| format!("the virtual register `{reg}` has no class"))?,
            )?;
            virtuals.push((reg, i));
            constraints.push(format!("={}{letter}", early(reg)));
        } else {
            constraints.push(format!(
                "={}{{{}}}",
                early(reg),
                reg.split('.').next().unwrap_or(reg)
            ));
        }
    }
    for (i, (reg, class)) in ins.iter().enumerate() {
        let number = outs.len() + i;
        if reg.starts_with('$') {
            if let Some((_, tied)) = virtuals.iter().find(|(v, _)| v == reg).copied() {
                constraints.push(tied.to_string());
            } else {
                let letter = class_letter(
                    arch,
                    class.ok_or_else(|| format!("the virtual register `{reg}` has no class"))?,
                )?;
                virtuals.push((reg, number));
                constraints.push(letter.to_owned());
            }
        } else {
            constraints.push(format!("{{{}}}", reg.split('.').next().unwrap_or(reg)));
        }
    }
    let region = *module
        .op(block)
        .regions
        .first()
        .ok_or("a block without a body")?;
    let declared = strings(module, ctx, block, "clobbers");
    for c in &declared {
        constraints.push(clobber(arch, c));
    }
    let mut warnings: Vec<String> = Vec::new();
    if attr_of(module, ctx, block, "exact_clobbers").is_none() {
        let found = infer(module, ctx, isa, arch, region);
        let is_out = |r: &str| {
            outs.iter()
                .any(|(o, _)| clobber_name(arch, o).as_deref() == Some(r))
        };
        let was_declared = |r: &str| {
            declared
                .iter()
                .any(|d| clobber_name(arch, d).as_deref() == Some(r))
        };
        for r in &found.regs {
            // a virtual register is LLVM's: written, it must also be an output
            if let Some(v) = r.strip_prefix('$') {
                if !outs.iter().any(|(o, _)| *o == format!("${v}")) {
                    warnings.push(format!("${v}"));
                }
            } else if !is_out(r) && !was_declared(r) {
                constraints.push(clobber(arch, r));
            }
        }
        if found.memory && !declared.contains(&"memory") {
            constraints.push("~{memory}".to_owned());
        }
    }
    let mut labels: Vec<&'static str> = Vec::new();
    for &b in &module.region(region).blocks {
        for op in module.block_ops(b) {
            if module.get_string(module.op(op).name) == "asm.label" {
                if let Some(n) = str_of(module, ctx, op, "name")
                    .filter(|n| !n.bytes().all(|c| c.is_ascii_digit()))
                {
                    labels.push(n);
                }
            }
        }
    }
    let em = Emitter {
        module,
        ctx,
        style,
        virtuals,
        labels,
    };
    let mut lines: Vec<String> = Vec::new();
    for &b in &module.region(region).blocks {
        for op in module.block_ops(b) {
            let operands = || -> &[AsmOperand] {
                let payload = module.op(op).payload;
                if payload.is_valid() {
                    module
                        .asm_operands
                        .get(payload.to_u32s().0 as usize)
                        .map_or(&[], |b| &b[..])
                } else {
                    &[]
                }
            };
            match module.get_string(module.op(op).name) {
                "asm.label" => {
                    let name = str_of(module, ctx, op, "name").ok_or("a label without a name")?;
                    lines.push(format!("{}:", em.label(name)));
                }
                "asm.raw" => {
                    let Some(AttrValue::List(words, _)) = attr_of(module, ctx, op, "words") else {
                        continue;
                    };
                    let words: Vec<String> = words
                        .iter()
                        .filter_map(|w| {
                            if let AttrValue::Int(id, _) = w {
                                module.get_int(*id).map(|n| format!("{n:#x}"))
                            } else {
                                None
                            }
                        })
                        .collect();
                    lines.push(format!(".inst {}", words.join(", ")));
                }
                "asm.directive" => {
                    let name =
                        str_of(module, ctx, op, "name").ok_or("a directive without a name")?;
                    let sep = if attr_of(module, ctx, op, "comma").is_some() {
                        ", "
                    } else {
                        " "
                    };
                    let list = operands()
                        .iter()
                        .map(|o| em.operand(o))
                        .collect::<Result<Vec<_>, _>>()?;
                    lines.push(format!(
                        ".{}{}{}",
                        name.trim_start_matches('.'),
                        if list.is_empty() { "" } else { " " },
                        list.join(sep)
                    ));
                }
                "asm.inst" => {
                    let mnemonic = str_of(module, ctx, op, "mnemonic")
                        .ok_or("an instruction without a mnemonic")?;
                    let mut line = String::new();
                    if let Some(p) = str_of(module, ctx, op, "predicate") {
                        line += &format!("{} ", escape(p));
                    }
                    for p in strings(module, ctx, op, "prefixes") {
                        line += &format!("{} ", escape(p));
                    }
                    let _ = write!(line, "{}", escape(mnemonic));
                    let list = operands()
                        .iter()
                        .map(|o| em.operand(o))
                        .collect::<Result<Vec<_>, _>>()?;
                    for (i, o) in list.iter().enumerate() {
                        line += if i == 0 { " " } else { ", " };
                        line += o;
                    }
                    lines.push(line);
                }
                other => return Err(format!("`{other}` inside an asm block")),
            }
        }
    }
    let has = |k: &str| attr_of(module, ctx, block, k).is_some();
    // x86 is written in Intel syntax: LLVM's assembler is switched to it for the block and back after (`asm_dialect`, MLIR's
    // way of saying it, is an enum attribute that has no constructor in MLIR's C API)
    let body = lines.join("\n");
    let text = if style == Style::Intel {
        format!(".intel_syntax noprefix\n{body}\n.att_syntax prefix")
    } else {
        body
    };
    Ok(Lowered {
        warnings,
        text,
        constraints: constraints.join(","),
        side_effects: has("volatile") || !(has("pure") || has("readonly")),
    })
}

/// What the VM needs to compile an `asm.block` to a function of its own (see `vm::asm`).
pub(crate) fn thunk_spec(
    ctx: &Context,
    module: &Module,
    block: OpId,
) -> Result<crate::vm::asm::AsmSpec, String> {
    use crate::vm::ffi::Kind;
    let arch = str_of(module, ctx, block, "arch").unwrap_or("");
    let found = ctx.extension::<AsmArchs>().get(arch);
    let isa = found.as_ref().and_then(|a| a.isa_arch()).map(|a| a.isa());
    let l = lower_block(module, ctx, isa, block).map_err(|why| format!("{arch}: {why}"))?;
    let data = module.op(block);
    let plain = |ty: TypeId| -> Result<Kind, String> {
        let kind = Kind::of_scalar(ctx, ty)?;
        match kind {
            Kind::Int { bits, .. } if bits <= 128 => Ok(kind),
            Kind::F16 | Kind::BF16 | Kind::F32 | Kind::F64 | Kind::Ptr => Ok(kind),
            // (x87 extended, IEEE quad and the PowerPC double-double travel as the integer of their bits)
            Kind::F80 | Kind::F128 | Kind::PpcF128 => Ok(kind),
            // a fixed vector of integers (a whole number of bytes each) or of `f16`, `bf16`, `f32`, `f64`
            Kind::Vector { elem, .. } => match elem {
                crate::vm::ffi::Scalar::Int { bits, .. } if bits % 8 == 0 && bits <= 64 => Ok(kind),
                crate::vm::ffi::Scalar::F16
                | crate::vm::ffi::Scalar::BF16
                | crate::vm::ffi::Scalar::F32
                | crate::vm::ffi::Scalar::F64 => Ok(kind),
                other => Err(format!("a vector of {other:?} cannot go in or out of a block the VM runs")),
            },
            other => Err(format!("a {other:?} cannot go in or out of a block the VM runs")),
        }
    };
    Ok(crate::vm::asm::AsmSpec {
        arch: arch.to_owned(),
        text: l.text,
        constraints: l.constraints,
        side_effects: l.side_effects,
        params: data
            .operands
            .iter()
            .map(|u| plain(module.value(u.value).ty))
            .collect::<Result<_, _>>()?,
        rets: data
            .results
            .iter()
            .map(|(v, _)| plain(module.value(*v).ty))
            .collect::<Result<_, _>>()?,
    })
}

/// Converts an `asm.block` into the ops MLIR gets: one `llvm.inline_asm` (several outputs come back as a struct, taken apart by
/// `llvm.extractvalue`). Nothing in the IR changes.
pub(crate) fn convert(
    ctx: &Context,
    module: &Module,
    block: OpId,
    emit: &mut MlirEmit,
) -> Result<bool, String> {
    let arch = str_of(module, ctx, block, "arch").unwrap_or("");
    host_can_assemble(module, arch)?;
    let found = ctx.extension::<AsmArchs>().get(arch);
    let isa = found.as_ref().and_then(|a| a.isa_arch()).map(|a| a.isa());
    let l = lower_block(module, ctx, isa, block).map_err(|why| format!("{arch}: {why}"))?;
    for reg in &l.warnings {
        emit.warn(format!("the block writes `{reg}`, which is only an input: LLVM assumes inputs survive, so bind it in `outs` too"));
    }
    let data = module.op(block);
    let operands: Vec<MlirValue> = data
        .operands
        .iter()
        .map(|u| MlirValue::Ir(u.value))
        .collect();
    let types: Vec<TypeId> = data
        .results
        .iter()
        .map(|(v, _)| module.value(*v).ty)
        .collect();
    let mut attrs = vec![
        ("asm_string", MlirAttr::Str(l.text)),
        ("constraints", MlirAttr::Str(l.constraints)),
    ];
    if l.side_effects {
        attrs.push(("has_side_effects", MlirAttr::Unit));
    }
    // `llvm.inline_asm` has one result: several outputs come back as a struct
    let packed = if types.len() > 1 {
        vec![ctx.extension::<LlvmTypes>().struct_of(ctx, module, &types)]
    } else {
        types.clone()
    };
    let made = emit.op("llvm.inline_asm", &operands, &packed, attrs);
    let results = if types.len() > 1 {
        types
            .iter()
            .enumerate()
            .map(|(i, ty)| {
                emit.op(
                    "llvm.extractvalue",
                    &[made[0]],
                    &[*ty],
                    vec![("position", MlirAttr::DenseI64(vec![i as i64]))],
                )[0]
            })
            .collect()
    } else {
        made
    };
    emit.replace_with(&results);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use crate::{
        parser::ir::{
            mlir::{MlirAttr, MlirEmit},
            walk::ops_under,
        },
        testing::convert::run,
    };

    /// What the `asm` dialect converts the first `asm.block` of `src` into, or why not.
    fn converted(src: &str) -> Result<MlirEmit, String> {
        let c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let op = ops_under(&c.module, c.module.root)
            .into_iter()
            .find(|&o| c.module.get_string(c.module.op(o).name) == "asm.block")
            .expect("an asm.block");
        let dialect = c
            .module
            .resolve_dialect(&c.ctx, c.module.op(op).dialect)
            .expect("the asm dialect");
        let mut emit = MlirEmit::default();
        match dialect.mlir_convert(&c.ctx, &c.module, op, &mut emit)? {
            true => Ok(emit),
            false => Err("the block crosses as it is".into()),
        }
    }

    fn string(emit: &MlirEmit, key: &str) -> String {
        match emit.ops[0].attrs.iter().find(|(k, _)| k == key) {
            Some((_, MlirAttr::Str(s))) => s.clone(),
            other => panic!("no string `{key}`: {other:?}"),
        }
    }

    fn has(emit: &MlirEmit, key: &str) -> bool {
        emit.ops[0].attrs.iter().any(|(k, _)| k == key)
    }

    fn constraints(emit: &MlirEmit) -> String {
        string(emit, "constraints")
    }

    #[test]
    fn fixed_registers_become_register_constraints() {
        let e = converted("func.func @f(%a: i64, %b: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) clobbers(x9, memory) volatile {\n add x0, x0, x1\n }\n func.return %r : i64\n}").unwrap();
        assert_eq!(e.ops.len(), 1);
        assert_eq!(e.ops[0].name, "llvm.inline_asm");
        assert_eq!(string(&e, "asm_string"), "add x0, x0, x1");
        assert_eq!(constraints(&e), "={x0},{x0},{x1},~{x9},~{memory}");
        assert!(has(&e, "has_side_effects"));
        assert_eq!(e.results.len(), 1);
    }

    #[test]
    fn virtual_registers_become_numbered_operands() {
        let e = converted("func.func @f(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(gp64 $a = %a) outs(gp64 $r : i64) pure {\n add $r, $a, #1\n }\n func.return %r : i64\n}").unwrap();
        // the output is operand 0, the input operand 1
        assert_eq!(string(&e, "asm_string"), "add ${0}, ${1}, #1");
        assert_eq!(constraints(&e), "=&r,r");
        assert!(!has(&e, "has_side_effects"));
    }

    #[test]
    fn a_virtual_register_in_and_out_is_tied() {
        let e = converted("func.func @f(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(gp64 $v = %a) outs(gp64 $v : i64) {\n add $v, $v, #1\n }\n func.return %r : i64\n}").unwrap();
        assert_eq!(string(&e, "asm_string"), "add ${0}, ${0}, #1");
        assert_eq!(constraints(&e), "=r,0");
    }

    #[test]
    fn x86_is_intel_syntax_with_sized_memory_operands() {
        let e = converted("func.func @f(%a: i64, %p: !llvm.ptr) -> i64 {\n %r = asm.block x86_64 ins(rax = %a, rbx = %p) outs(rax : i64) clobbers(cc) {\n add rax, [rbx + 8] : i64\n }\n func.return %r : i64\n}").unwrap();
        let text = string(&e, "asm_string");
        assert!(
            text.starts_with(".intel_syntax noprefix\n") && text.ends_with("\n.att_syntax prefix"),
            "{text}"
        );
        assert!(text.contains("add rax, qword ptr [rbx + 8]"), "{text}");
        assert!(constraints(&e).contains("~{flags}"));
    }

    #[test]
    fn labels_are_made_unique_per_use_of_the_block() {
        let e = converted("func.func @f(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) {\n loop:\n sub x0, x0, #1\n cbnz x0, loop\n }\n func.return %r : i64\n}").unwrap();
        let text = string(&e, "asm_string");
        assert!(
            text.contains("${:private}loop${:uid}:") && text.contains("cbnz x0, ${:private}loop${:uid}"),
            "{text}"
        );
    }

    #[test]
    fn what_has_no_llvm_inline_assembly_is_an_error() {
        let why = converted("func.func @f(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(frob $a = %a) outs(x0 : i64) {\n mov x0, $a\n }\n func.return %r : i64\n}").unwrap_err();
        assert!(why.contains("frob"), "{why}");
    }

    #[test]
    fn several_outputs_come_back_as_a_struct() {
        let e = converted("func.func @f(%a: i64) -> (i64, i64) {\n %x, %y = asm.block aarch64 ins(gp64 $a = %a) outs(gp64 $x : i64, gp64 $y : i64) {\n add $x, $a, #1\n add $y, $a, #2\n }\n func.return %x, %y : i64, i64\n}").unwrap();
        let names: Vec<_> = e.ops.iter().map(|o| o.name).collect();
        assert_eq!(
            names,
            ["llvm.inline_asm", "llvm.extractvalue", "llvm.extractvalue"]
        );
        assert_eq!(constraints(&e), "=&r,=&r,r");
        assert_eq!(e.ops[2].attrs[0].1, MlirAttr::DenseI64(vec![1]));
        assert_eq!(e.results.len(), 2);
    }

    #[test]
    fn what_the_body_writes_is_a_clobber_unless_it_is_an_output() {
        // x0 is the output; x9 and the flags are written and not declared
        let e = converted("func.func @f(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) {\n mov x9, x0\n adds x0, x9, #1\n }\n func.return %r : i64\n}").unwrap();
        assert_eq!(constraints(&e), "={x0},{x0},~{x9},~{nzcv}");
    }

    #[test]
    fn stores_calls_and_writeback_are_found() {
        let e = converted("func.func @f(%p: !llvm.ptr) {\n asm.block aarch64 ins(x1 = %p) {\n str x1, [x1]\n ldr x2, [x1], #8\n ldp x3, x4, [x1, #16]!\n }\n func.return\n}").unwrap();
        // the store: memory; `ldr x2, [x1], #8`: x2 and the base x1; `ldp`: x3, x4 and the base again
        assert_eq!(constraints(&e), "{x1},~{x2},~{x1},~{x3},~{x4},~{memory}");
        let c = converted("func.func @f() {\n asm.block aarch64 {\n bl @g\n }\n func.return\n}")
            .unwrap();
        assert!(constraints(&c).contains("~{x30}") && constraints(&c).contains("~{memory}"));
    }

    #[test]
    fn exact_clobbers_replace_the_inference() {
        let e = converted("func.func @f(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) clobbers exact(x10) {\n mov x9, x0\n }\n func.return %r : i64\n}").unwrap();
        assert_eq!(constraints(&e), "={x0},{x0},~{x10}");
    }

    #[test]
    fn narrow_spellings_clobber_the_whole_register() {
        let e = converted("func.func @f() {\n asm.block aarch64 {\n mov w9, #1\n fmov d8, #1.0\n }\n func.return\n}").unwrap();
        assert!(constraints(&e).contains("~{x9}"), "{}", constraints(&e));
    }

    #[test]
    fn x86_implicit_definitions_are_found() {
        let e = converted("func.func @f(%a: i64) -> i64 {\n %r = asm.block x86_64 ins(rax = %a) outs(rax : i64) {\n mul rbx\n }\n func.return %r : i64\n}").unwrap();
        // `mul rbx` writes rdx:rax and the flags
        assert_eq!(constraints(&e), "={rax},{rax},~{rdx},~{flags}");
    }

    #[test]
    fn writing_an_input_register_is_a_warning() {
        let e = converted("func.func @f(%a: i64) -> i64 {\n %r = asm.block aarch64 ins(gp64 $a = %a) outs(x0 : i64) {\n add $a, $a, #1\n mov x0, $a\n }\n func.return %r : i64\n}").unwrap();
        assert!(
            e.warnings.iter().any(|w| w.contains("$a")),
            "{:?}",
            e.warnings
        );
    }
}
