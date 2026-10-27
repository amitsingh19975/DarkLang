//! Verifying an `asm.block` against its architecture: registers, mnemonics, operand counts.
//!
//! This is the asm dialect's part of the dialect verifier, which runs last in the standard
//! pipeline, after the target has been resolved and the branches that cannot be taken are gone.
//! That placement is what makes these checks possible: a block for `x86_64` inside a branch that
//! is only taken when the target is x86 is meant to be dead on any other target; by the time the
//! dialects are verified it has been removed, and whatever is left either belongs to this target
//! or is a mistake. A block whose architecture is not the target's is reported as that mistake.
//! (The ISA blobs are only decompressed on first use, so a module with no asm never pays for one.)
//!
//! What is checked:
//! - the block's architecture exists, and is the module's target (`ptx` is device code, with its
//!   own target, and is not compared);
//! - `ins`/`outs`: registers are registers of the architecture and none is bound twice as an
//!   input; a virtual register (`$a`) has a class, the class exists, and no name is declared twice;
//! - `clobbers`: registers, or `memory`, `cc` and the flag registers;
//! - each instruction: the prefixes are the architecture's, the mnemonic exists (a nearest-name
//!   suggestion if not), every register named is a register of the architecture (a virtual one
//!   was declared), and the operands fit some form of the mnemonic (see `Isa::check_operands`
//!   for how much that can say: the count always, the register classes where the blob's form is
//!   shaped like the text);
//! - labels are not defined twice.
//!
//! Every finding says how to write it right. Findings that only the instruction table makes are
//! warnings unless the run is strict (the table has no assembler aliases).
//!
//! Not yet: features against the target CPU, immediate ranges, and how well a bound value's type
//! fits its register class; the blob does not carry the information.

use ahash::AHashMap;
use dark_lang_isa::{Given, Isa, OperandCheck};

use crate::parser::{
    cst::asm::{AsmArch, AsmArchs},
    dialects::asm::arch::IsaArch,
    ir::{
        attr::AttrValue,
        ids::OpId,
        operands::{AsmMem, AsmMemTerm, AsmOperand},
    },
    utils::closest_match,
    verify::{DialectVerify, Severity, VerifyCx, report},
};
use super::{AsmDialect, structure};
use dark_lang_features::cpu::CpuArch;

impl DialectVerify for AsmDialect {
    fn verify(&self, cx: &VerifyCx<'_>, ops: &[OpId]) {
        for &op in ops {
            if cx.module().get_string(cx.module().op(op).name) == "asm.block" {
                verify_block(cx, op);
            }
        }
    }
}

/// Names that are not registers but are valid in `clobbers(...)`.
pub(super) const SPECIAL_CLOBBERS: &[&str] = &[
    "memory", "cc", "nzcv", "fpsr", "fpcr", "eflags", "flags", "mxcsr", "fflags", "frm", "vl", "vtype",
];

/// Whether the host-family asm architecture `name` is the one `target` runs; `None` for device
/// code (`ptx`, `amdgcn`, `spirv`), which has a target of its own that the module does not name.
fn arch_matches(name: &str, target: CpuArch) -> Option<bool> {
    Some(match name {
        "aarch64" => matches!(target, CpuArch::AArch64 | CpuArch::AArch64Be | CpuArch::Arm64_32),
        "x86_64" => target == CpuArch::X86_64,
        "riscv64" => target == CpuArch::RiscV64,
        "mips" => matches!(target, CpuArch::Mips32 | CpuArch::Mips64),
        "powerpc" => matches!(target, CpuArch::Ppc32 | CpuArch::Ppc64),
        "sparc" => matches!(target, CpuArch::Sparc32 | CpuArch::Sparc64),
        "systemz" => target == CpuArch::SystemZ,
        "avr" => target == CpuArch::Avr,
        "msp430" => target == CpuArch::Msp430,
        "lanai" => target == CpuArch::Lanai,
        "xcore" => target == CpuArch::XCore,
        "ve" => target == CpuArch::Ve,
        "loongarch" => matches!(target, CpuArch::LoongArch32 | CpuArch::LoongArch64),
        "arm" => matches!(target, CpuArch::AArch32 | CpuArch::AArch32Be),
        "wasm" => matches!(target, CpuArch::Wasm32 | CpuArch::Wasm64),
        _ => return None,
    })
}

/// Whether the asm architecture `name` is the one `target` runs. Device code has its own target.
fn is_target_arch(name: &str, target: CpuArch) -> bool {
    arch_matches(name, target).unwrap_or(true)
}

/// Whether the target has what one clause of an instruction's requirements asks for: `avx2`, or
/// `a&b|c` (a and b, or c). A feature nothing is known about for the target is taken as there, so
/// an instruction is never called unavailable for a reason that cannot be checked.
fn clause_holds(target: &dark_lang_features::target::TargetSpec, clause: &str) -> bool {
    clause.split('|').any(|alternative| alternative.split('&').all(|feature| target.feature(feature) != Some(false)))
}

/// What the target lacks for the instruction, when no form of it is available: for each form, the
/// clauses of its requirements the target does not meet, as the alternatives to choose between
/// (`avx`, or `avx2`). `None` when some form is available.
fn missing_requirement(target: &dark_lang_features::target::TargetSpec, isa: &Isa<'static>, forms: &[usize]) -> Option<String> {
    let mut options: Vec<String> = Vec::new();
    for &form in forms {
        let missing: Vec<String> = isa.instrs[form]
            .features
            .iter()
            .copied()
            .filter(|clause| !clause_holds(target, clause))
            .map(|clause| {
                let alternatives: Vec<String> = clause.split('|').map(|alt| alt.replace('&', "` and `")).collect();
                format!("`{}`", alternatives.join("` or `"))
            })
            .collect();
        if missing.is_empty() {
            return None;
        }
        let option = missing.join(" and ");
        if !options.contains(&option) {
            options.push(option);
        }
    }
    // the few the instruction most often needs: the table can list a dozen encodings of one mnemonic
    options.sort_by_key(|option| option.len());
    let more = options.len().saturating_sub(4);
    options.truncate(4);
    let mut text = options.join(", or ");
    if more > 0 {
        text.push_str(&format!(", or {more} more"));
    }
    Some(text)
}

/// What to say about a register that does not exist: the nearest real one, and how they look.
fn register_help(arch: &IsaArch, name: &str) -> String {
    let names = arch.register_names();
    let mut help = String::new();
    if let Some((nearest, _)) = closest_match(&name.to_ascii_lowercase(), &names, 2) {
        help.push_str(&format!("did you mean `{nearest}`? "));
    }
    let sample: Vec<&str> = names.iter().copied().step_by((names.len() / 6).max(1)).take(6).collect();
    help.push_str(&format!("registers of this architecture are written like {}", sample.join(", ")));
    help
}

/// The syntax of a binding, for the messages about `ins(...)` and `outs(...)`.
pub(super) const BINDING_SYNTAX: &str = "bind a register with `ins(x0 = %a)` and read one back with `outs(x0 : i64)`; let the allocator choose with a class and a name: `ins(gp64 $a = %a)`, `outs(gp64 $r : i64)`";

/// Whether the op has the attribute `key`, whatever its value.
pub(super) fn has_attr(cx: &VerifyCx<'_>, op: OpId, key: &str) -> bool {
    let module = cx.module();
    let key = module.intern_string(key);
    match cx.ctx().get_attr(module.op(op).attrs) {
        Some(AttrValue::Dict(items, _)) => items.iter().any(|(k, _)| *k == key),
        _ => false,
    }
}

pub(super) fn str_attr(cx: &VerifyCx<'_>, op: OpId, key: &str) -> Option<&'static str> {
    let module = cx.module();
    let key = module.intern_string(key);
    match cx.ctx().get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => match cx.ctx().get_attr(items.iter().find(|(k, _)| *k == key)?.1)? {
            AttrValue::Str(s, _) => Some(module.get_string(*s)),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn list_attr<'c>(cx: &'c VerifyCx<'_>, op: OpId, key: &str) -> Option<&'c [AttrValue]> {
    let module = cx.module();
    let key = module.intern_string(key);
    match cx.ctx().get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => match cx.ctx().get_attr(items.iter().find(|(k, _)| *k == key)?.1)? {
            AttrValue::List(items, _) => Some(items.as_slice()),
            _ => None,
        },
        _ => None,
    }
}

/// `(reg, class)` of one entry of `inputs` or `outputs`.
pub(super) fn binding(cx: &VerifyCx<'_>, entry: &AttrValue) -> Option<(&'static str, Option<&'static str>)> {
    let module = cx.module();
    let AttrValue::Dict(fields, _) = entry else { return None };
    let get = |name: &str| -> Option<&'static str> {
        let key = module.intern_string(name);
        match cx.ctx().get_attr(fields.iter().find(|(k, _)| *k == key)?.1)? {
            AttrValue::Str(s, _) => Some(module.get_string(*s)),
            _ => None,
        }
    };
    Some((get("reg")?, get("class")))
}

fn verify_block(cx: &VerifyCx<'_>, block: OpId) {
    let (check_target, strict) = (cx.options().check_target, cx.options().strict_table);
    let diagnostics = cx.diagnostics();
    let module = cx.module();
    let Some(arch_name) = str_attr(cx, block, "arch") else {
        report(cx, block, Severity::Error, "this asm block names no architecture", Some("write the architecture after `asm.block`: `asm.block aarch64 ins(x0 = %a) outs(x0 : i64) { ... }`".into()));
        return;
    };

    // an architecture that is not the target's survived target folding: it was not guarded
    if check_target && !is_target_arch(arch_name, module.target.arch()) {
        report(
            cx,
            block,
            Severity::Error,
            format!(
                "this `{arch_name}` assembly is in a module for `{}`: guard it with a target check so it is folded away for other targets",
                module.target.arch()
            ),
            Some(format!(
                "put the block in a branch of an `scf.if` whose condition is a target query, so the branch is removed on targets other than `{arch_name}`; or build it only for `{arch_name}`"
            )),
        );
        return;
    }

    let archs = cx.ctx().extension::<AsmArchs>();
    let Some(arch) = archs.get(arch_name) else {
        diagnostics.error_at(
            block,
            format!("unknown architecture `{arch_name}`; known: {}", archs.names().join(", ")),
        );
        return;
    };
    // an architecture without a blob (ptx, amdgcn) is checked by structure alone
    let table = arch.isa_arch().map(|a| (a, a.isa()));
    let (virtuals, plain_virtuals) = match table {
        Some((isa_arch, isa)) => {
            let v = check_bindings(cx, block, isa_arch, isa);
            check_clobbers(cx, block, isa_arch);
            (v, AHashMap::new())
        }
        None => {
            let v = structure::check_bindings(cx, block, arch.as_ref());
            structure::check_clobbers(cx, block, arch.as_ref());
            (AHashMap::new(), v)
        }
    };

    let Some(&region) = module.op(block).regions.first() else { return };
    let mut labels: AHashMap<&str, OpId> = AHashMap::new();
    for &b in &module.region(region).blocks {
        for op in module.block_ops(b) {
            match module.get_string(module.op(op).name) {
                "asm.inst" => match table {
                    Some((isa_arch, isa)) => check_instruction(cx, op, arch.as_ref(), isa_arch, isa, &virtuals, strict),
                    None => structure::check_instruction(cx, op, arch.as_ref(), &plain_virtuals),
                },
                "asm.label" => {
                    // numeric labels are local and may be defined again (`1:` ... `1b`, `1f`)
                    if let Some(name) = str_attr(cx, op, "name").filter(|n| !n.bytes().all(|b| b.is_ascii_digit())) {
                        if labels.insert(name, op).is_some() {
                            report(
                                cx,
                                op,
                                Severity::Error,
                                format!("the label `{name}` is defined twice in this block"),
                                Some("labels are local to the block: rename one, or use a numeric label (`1:` with `1b` and `1f`), which may be defined more than once".into()),
                            );
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// Checks `ins(...)` and `outs(...)` and returns the virtual registers they declare, by name, with
/// the index of the blob class each was declared with.
fn check_bindings(cx: &VerifyCx<'_>, block: OpId, arch: &IsaArch, isa: &Isa<'static>) -> AHashMap<&'static str, usize> {
    let _diagnostics = cx.diagnostics();
    let mut virtuals = AHashMap::new();
    let mut bound_inputs: Vec<&str> = Vec::new();

    for (key, is_input) in [("inputs", true), ("outputs", false)] {
        for entry in list_attr(cx, block, key).unwrap_or(&[]) {
            let Some((reg, class)) = binding(cx, entry) else { continue };
            if let Some(name) = reg.strip_prefix('$') {
                let Some(word) = class else {
                    report(
                        cx,
                        block,
                        Severity::Error,
                        format!("the virtual register `${name}` needs a class"),
                        Some(format!("write the class before the name: `{} gp64 ${name} = ...`. Classes: {}", if is_input { "ins(" } else { "outs(" }, arch.class_words().join(", "))),
                    );
                    continue;
                };
                let Some(index) = arch.blob_class(word).and_then(|c| isa.reg_class_index(c)) else {
                    report(
                        cx,
                        block,
                        Severity::Error,
                        format!("`{word}` is not a register class of this architecture"),
                        Some(format!("classes: {}", arch.class_words().join(", "))),
                    );
                    continue;
                };
                // an `outs` entry may name a virtual register an `ins` entry declared
                match virtuals.insert(reg, index) {
                    Some(previous) if is_input && previous != index => {
                        report(cx, block, Severity::Error, format!("`{reg}` is declared with two different classes"), Some(BINDING_SYNTAX.into()));
                    }
                    Some(_) if is_input => {
                        report(cx, block, Severity::Error, format!("`{reg}` is bound twice as an input"), Some("a register holds one input: bind each name once".into()));
                    }
                    _ => {}
                }
            } else {
                if !arch.is_register(reg) {
                    report(cx, block, Severity::Error, format!("`{reg}` is not a register of this architecture"), Some(register_help(arch, reg)));
                    continue;
                }
                if is_input {
                    if bound_inputs.contains(&reg) {
                        report(cx, block, Severity::Error, format!("the register `{reg}` is bound twice as an input"), Some("a register holds one input: bind each register once, or use a virtual register (`ins(gp64 $a = %a)`) and let the allocator choose".into()));
                    }
                    bound_inputs.push(reg);
                }
            }
        }
    }
    virtuals
}

fn check_clobbers(cx: &VerifyCx<'_>, block: OpId, arch: &IsaArch) {
    for entry in list_attr(cx, block, "clobbers").unwrap_or(&[]) {
        let AttrValue::Str(name, _) = entry else { continue };
        let name = cx.module().get_string(*name);
        if !arch.is_register(name) && !SPECIAL_CLOBBERS.contains(&name.to_ascii_lowercase().as_str()) {
            report(
                cx,
                block,
                Severity::Error,
                format!("`{name}` cannot be clobbered: it is neither a register of this architecture nor `memory` or a flag register"),
                Some(format!(
                    "list registers and these specials: {}. `clobbers(x9, memory)` adds to what is inferred from the body; `clobbers exact(...)` replaces it",
                    SPECIAL_CLOBBERS.join(", ")
                )),
            );
        }
    }
}

/// A register named in the body, as the check wants it. Reports what is wrong with it.
fn register<'n>(
    cx: &VerifyCx<'_>,
    inst: OpId,
    name: &'n str,
    arch: &IsaArch,
    virtuals: &AHashMap<&'static str, usize>,
) -> Given<'n> {
    if name.starts_with('$') {
        return match virtuals.get(name) {
            Some(&class) => Given::Virtual { class },
            // MIPS spells its own registers with a `$`: `$t0`, `$sp`
            None if arch.name() == "mips" => Given::AliasReg,
            None => {
                report(
                    cx,
                    inst,
                    Severity::Error,
                    format!("the virtual register `{name}` is not declared in `ins(...)` or `outs(...)`"),
                    Some(format!("declare it with a class: `ins(gp64 {name} = %v)` for an input or `outs(gp64 {name} : i64)` for a result")),
                );
                Given::AliasReg
            }
        };
    }
    if arch.isa().is_valid_reg(name) {
        // `v0.8b`: which class a vector register is in depends on its arrangement, which the blob
        // keeps in the mnemonic (`cnt.8b`), not on the register
        if name.contains('.') { Given::AliasReg } else { Given::Reg(name) }
    } else if arch.is_alias(name) {
        Given::AliasReg
    } else {
        report(cx, inst, Severity::Error, format!("`{name}` is not a register of this architecture"), Some(register_help(arch, name)));
        Given::AliasReg
    }
}

fn check_instruction(
    cx: &VerifyCx<'_>,
    inst: OpId,
    arch: &dyn crate::parser::cst::asm::AsmArch,
    isa_arch: &IsaArch,
    isa: &Isa<'static>,
    virtuals: &AHashMap<&'static str, usize>,
    strict: bool,
) {
    let (module, _diagnostics) = (cx.module(), cx.diagnostics());
    // what only the table says: an error when strict, a warning otherwise
    let severity = if strict { Severity::Error } else { Severity::Warning };
    let finding = |message: String, help: Option<String>| report(cx, inst, severity, message, help);
    // the forms of an instruction, as the help for a message about it
    let forms_help = |key: &str| -> Option<String> {
        let forms = isa.describe_forms(key, 6);
        (!forms.is_empty()).then(|| format!("forms in the instruction table:\n  {}", forms.join("\n  ")))
    };
    let Some(written) = str_attr(cx, inst, "mnemonic") else { return };
    let mnemonic = written.to_ascii_lowercase();

    for prefix in list_attr(cx, inst, "prefixes").unwrap_or(&[]) {
        if let AttrValue::Str(p, _) = prefix {
            let p = module.get_string(*p);
            if !arch.is_prefix(p) {
                let known = isa_arch.prefix_words();
                let help = if known.is_empty() {
                    "this architecture has no instruction prefixes".to_owned()
                } else {
                    format!("prefixes of this architecture: {}", known.join(", "))
                };
                report(cx, inst, Severity::Error, format!("`{p}` is not an instruction prefix of this architecture"), Some(help));
            }
        }
    }

    // the operands, as the check wants them
    let payload = module.op(inst).payload;
    let operands: &[AsmOperand] = if payload.is_valid() {
        module.asm_operands.get(payload.to_u32s().0 as usize).map_or(&[], |b| &b[..])
    } else {
        &[]
    };
    let mut given: Vec<Given<'_>> = Vec::with_capacity(operands.len());
    for operand in operands {
        given.push(match operand {
            AsmOperand::Reg(id, _) => register(cx, inst, module.get_ident(*id), isa_arch, virtuals),
            AsmOperand::RegList(regs) => {
                for (id, _) in regs {
                    register(cx, inst, module.get_ident(*id), isa_arch, virtuals);
                }
                Given::RegList
            }
            AsmOperand::Imm { .. } | AsmOperand::Real { .. } | AsmOperand::Str(..) => Given::Imm,
            AsmOperand::Shift { .. } => Given::Shift,
            AsmOperand::SymbolicImm(_) => Given::Symbolic,
            AsmOperand::Label(id, _) => {
                let name = module.get_ident(*id);
                // `x99` is not a label: the register that does not exist
                if looks_like_register(isa, name) {
                    report(cx, inst, Severity::Error, format!("`{name}` is not a register of this architecture"), Some(register_help(isa_arch, name)));
                }
                Given::Label
            }
            AsmOperand::SymbolRef(_) => Given::Label,
            AsmOperand::Mem(mem) => {
                check_memory(cx, inst, mem, isa_arch, virtuals);
                Given::Mem
            }
        });
    }

    // The blob keeps a NEON instruction under `mnemonic.arrangement` (`cnt.8b`), the arrangement
    // being the one of the first vector register written. `b.eq` and the like are kept under the
    // part before the dot.
    let arrangement = operands.iter().find_map(|o| match o {
        AsmOperand::Reg(id, _) => module.get_ident(*id).split_once('.').map(|(_, a)| a.to_ascii_lowercase()),
        AsmOperand::RegList(regs) => regs
            .first()
            .and_then(|(id, _)| module.get_ident(*id).split_once('.').map(|(_, a)| a.to_ascii_lowercase())),
        _ => None,
    });
    let with_arrangement = arrangement.map(|a| format!("{mnemonic}.{a}"));
    let base = mnemonic.split('.').next().unwrap_or(&mnemonic);
    let key = [with_arrangement.as_deref(), Some(mnemonic.as_str()), Some(base)]
        .into_iter()
        .flatten()
        .find(|k| !isa.forms(k).is_empty());

    let Some(key) = key else {
        // The table has no entry. That is a mistake or an assembler alias (`rdcycle`, `mov` for an
        // `orr`): the table lists encodings, not aliases, so this cannot be an error.
        let known: Vec<&str> = isa.mnemonics().collect();
        let mut message = format!("`{written}` is not in the instruction table of {}: a misspelling, or an assembler alias this check cannot see", arch.name());
        if let Some((nearest, _)) = closest_match(&mnemonic, &known, 2) {
            message.push_str(&format!(" (did you mean `{nearest}`?)"));
        }
        let nearest_forms = closest_match(&mnemonic, &known, 2).and_then(|(nearest, _)| forms_help(nearest));
        finding(message, nearest_forms);
        return;
    };

    // the instruction must exist on the target's core: LLVM's table says which features it needs
    let target = &cx.module().target;
    if arch_matches(arch.name(), target.arch()) == Some(true) {
        if let Some(needs) = missing_requirement(target, isa, isa.forms(key)) {
            finding(
                format!("`{written}` needs {needs}, which the target `{target}` does not have"),
                Some(format!(
                    "guard the block with `target.is {{feature = \"...\"}}` (or a `target` function attribute), or compile for a core that has it: `--target {triple}:<core>` or `--target {triple}:generic,+<feature>`",
                    triple = target.triple.llvm_string()
                )),
            );
        }
    }

    // an instruction may be written without its operands when they are implicit (`ret`, `movsb`)
    if given.is_empty() {
        return;
    }
    match isa.check_operands(key, &given) {
        OperandCheck::Ok | OperandCheck::UnknownMnemonic => {}
        OperandCheck::Arity { counts } => {
            let wanted = counts.iter().map(usize::to_string).collect::<Vec<_>>().join(" or ");
            finding(format!("`{written}` takes {wanted} operand(s), found {}", given.len()), forms_help(key));
        }
        OperandCheck::Mismatch { position, wanted } => {
            finding(format!("operand {} of `{written}` should be {wanted}", position + 1), forms_help(key));
        }
    }
}

/// A name that is a register's prefix followed by a number that is not one of its registers: a
/// mistyped register (`x99`, `r40`) rather than a label (`L1`, `done`).
fn looks_like_register(isa: &Isa<'static>, name: &str) -> bool {
    let digits = name.len() - name.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    if digits == 0 || digits == name.len() {
        return false;
    }
    let prefix = &name[..name.len() - digits];
    if prefix.len() > 3 || !prefix.chars().all(|c| c.is_ascii_alphabetic()) {
        return false;
    }
    let prefix = prefix.to_ascii_lowercase();
    isa.reg_classes.iter().flat_map(|c| &c.regs).any(|r| {
        r.to_ascii_lowercase()
            .strip_prefix(prefix.as_str())
            .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
    })
}

/// The registers inside a memory operand.
fn check_memory(cx: &VerifyCx<'_>, inst: OpId, mem: &AsmMem, arch: &IsaArch, virtuals: &AHashMap<&'static str, usize>) {
    for term in &mem.terms {
        let id = match term {
            AsmMemTerm::Reg { name, .. } => Some(*name),
            AsmMemTerm::Scaled { reg, .. } => Some(*reg),
            _ => None,
        };
        if let Some(id) = id {
            register(cx, inst, cx.module().get_ident(id), arch, virtuals);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        parser::{dialects::asm::AsmDialect, pass::PassManager, verify::DialectVerifyPass},
        testing::convert::run_with,
    };
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
    use dark_lang_features::{os::OperatingSystem, triple::TargetTriple};

    /// Converts `src`, verifies its asm blocks as a module for `target`, and returns the report
    /// and whether the pass ran clean.
    fn verify(src: &str, target: CpuArch, pass: DialectVerifyPass) -> (String, bool) {
        verify_spec(src, dark_lang_features::target::TargetSpec::new(TargetTriple::new(target, OperatingSystem::Linux)), pass)
    }

    fn verify_spec(src: &str, spec: dark_lang_features::target::TargetSpec, pass: DialectVerifyPass) -> (String, bool) {
        // the statements go in a function whose parameters are the values the blocks bind
        let wrapped = format!("func.func @f(%a: i64, %b: i64, %c: i64) {{\n{src}\n func.return\n}}");
        let mut c = run_with(&wrapped, Arc::new(AsmDialect));
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        c.module.target = spec;
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut manager = PassManager::new();
        manager.add(pass);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        (capture.take(), ok)
    }

    /// The report as one line of words: the renderer wraps long text and draws boxes around help.
    fn flatten(report: &str) -> String {
        report
            .chars()
            .map(|c| if "│╭╮╰╯─┤├┆┌┐└┘┬┴┼╎".contains(c) { ' ' } else { c })
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn clean(src: &str, target: CpuArch) {
        let (report, ok) = verify(src, target, DialectVerifyPass::new());
        assert!(ok, "expected no errors:\n{report}");
    }

    fn rejected(src: &str, target: CpuArch, needle: &str) {
        rejected_by(DialectVerifyPass::new(), src, target, needle);
    }

    fn rejected_strict(src: &str, target: CpuArch, needle: &str) {
        rejected_by(DialectVerifyPass::new().strict(), src, target, needle);
    }

    fn rejected_by(pass: DialectVerifyPass, src: &str, target: CpuArch, needle: &str) {
        let (report, ok) = verify(src, target, pass);
        assert!(!ok, "expected an error containing `{needle}`");
        let flat = flatten(&report);
        assert!(flat.contains(needle), "wanted `{needle}` in:\n{report}");
    }

    #[test]
    fn valid_blocks_pass() {
        clean("%sum = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) clobbers(x9, nzcv) volatile {\n  adds x0, x0, x1\n}", CpuArch::AArch64);
        clean("%r = asm.block aarch64 ins(gp64 $a = %a, gp64 $b = %b) outs(gp64 $r : i64) {\n  add $r, $a, $b\n}", CpuArch::AArch64);
        clean("asm.block aarch64 { nop }", CpuArch::AArch64);
        clean("%lo, %hi = asm.block x86_64 outs(eax : i32, edx : i32) volatile { rdtsc }", CpuArch::X86_64);
        clean("asm.block x86_64 clobbers(flags, memory, cc) {\n  mov rax, rbx\n}", CpuArch::X86_64);
    }

    #[test]
    fn a_block_for_another_architecture_is_a_mistake_unless_the_target_is_ignored() {
        let src = "asm.block x86_64 { nop }";
        rejected(src, CpuArch::AArch64, "guard it with a target check");
        let (_, ok) = verify(src, CpuArch::AArch64, DialectVerifyPass::new().any_target());
        assert!(ok, "checked against its own architecture instead");
    }

    #[test]
    fn mnemonics_registers_and_counts() {
        // registers that do not exist are errors
        rejected("asm.block aarch64 { add x0, x99, x1 }", CpuArch::AArch64, "`x99` is not a register");
        rejected("asm.block x86_64 { mov rax, r99 }", CpuArch::X86_64, "`r99` is not a register");
        // what only the instruction table says is an error when strict, a warning otherwise: the
        // table has no assembler aliases (`mov x0, x1` is an `orr`)
        rejected_strict("asm.block aarch64 { add x0, x1 }", CpuArch::AArch64, "takes");
        rejected_strict("asm.block x86_64 { mov rax, rbx, rcx }", CpuArch::X86_64, "takes 1 or 2");
        rejected_strict("asm.block aarch64 { addd x0, x0, x1 }", CpuArch::AArch64, "did you mean `add");
        let (report, ok) = verify("asm.block aarch64 { add x0, x1 }", CpuArch::AArch64, DialectVerifyPass::new());
        assert!(ok, "a warning, not an error:\n{report}");
        assert!(report.contains("warning") && report.contains("takes"), "{report}");
        clean("asm.block aarch64 { mov x0, x1 }", CpuArch::AArch64);
        // implicit operands: written without any
        clean("asm.block x86_64 { rep movsb }", CpuArch::X86_64);
        // NEON: the arrangement is part of the blob's mnemonic
        clean("asm.block aarch64 { cnt v0.8b, v0.8b\n addv b0, v0.8b }", CpuArch::AArch64);
    }

    #[test]
    fn registers_must_be_the_right_class_in_a_plain_form() {
        // an immediate where the second register goes
        rejected_strict("asm.block riscv64 { addi a0, 5, a1 }", CpuArch::RiscV64, "operand 2");
        clean("asm.block riscv64 { addi a0, a1, 5 }", CpuArch::RiscV64);
    }

    #[test]
    fn bindings_and_virtual_registers() {
        rejected("asm.block aarch64 ins(x0 = %a, x0 = %b) { nop }", CpuArch::AArch64, "bound twice");
        rejected("asm.block aarch64 ins(x77 = %a) { nop }", CpuArch::AArch64, "not a register");
        rejected("asm.block aarch64 { add $t, x0, x1 }", CpuArch::AArch64, "`$t` is not declared");
        rejected("asm.block aarch64 clobbers(banana) { nop }", CpuArch::AArch64, "cannot be clobbered");
    }

    #[test]
    fn every_kind_of_finding_says_how_to_write_it() {
        // a register that does not exist: the nearest real one and how they look
        rejected("asm.block aarch64 { add x0, x99, x1 }", CpuArch::AArch64, "registers of this architecture are written like");
        // an operand count: the forms the table lists, as signatures
        rejected_strict("asm.block aarch64 { add x0, x1 }", CpuArch::AArch64, "forms in the instruction table:");
        rejected_strict("asm.block aarch64 { add x0, x1 }", CpuArch::AArch64, "add <GPR");
        // a virtual register used but never declared: the syntax that declares it
        rejected("asm.block aarch64 { add $t, x0, x1 }", CpuArch::AArch64, "`ins(gp64 $t = %v)`");
        // an unknown class: the classes there are
        rejected("asm.block aarch64 ins(gp99 $a = %a) { nop }", CpuArch::AArch64, "classes: gp32, gp64");
        // a block for another architecture: how to guard it
        rejected("asm.block x86_64 { nop }", CpuArch::AArch64, "`scf.if` whose condition is a target query");
        // clobbers: what is accepted
        rejected("asm.block aarch64 clobbers(banana) { nop }", CpuArch::AArch64, "`clobbers exact(...)` replaces it");
        // a mnemonic the table lacks: the forms of the nearest one
        let (report, _) = verify("asm.block aarch64 { addd x0, x0, x1 }", CpuArch::AArch64, DialectVerifyPass::new());
        let flat = flatten(&report);
        assert!(flat.contains("did you mean `add") && flat.contains("forms in the instruction table"), "{report}");
    }

    #[test]
    fn a_label_defined_twice() {
        rejected("asm.block aarch64 {\nstart:\n  nop\nstart:\n  nop\n}", CpuArch::AArch64, "defined twice");
        rejected("asm.block aarch64 {\nstart:\n  nop\nstart:\n  nop\n}", CpuArch::AArch64, "a numeric label");
    }

    #[test]
    fn ptx_has_nothing_to_check_against() {
        clean("asm.block ptx {\n  add.s32 %r1, %r2, %r3\n}", CpuArch::AArch64);
    }

    #[test]
    fn the_reference_files_verify_clean_for_every_architecture() {
        for file in ["asm.dil", "asm_reference.dil"] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/dil").join(file);
            let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let mut c = run_with(&src, Arc::new(AsmDialect));
            if c.has_error {
                // the reference files leave their inputs undefined: only the asm matters here
                eprintln!("{file}: converted with diagnostics, verifying anyway");
            }
            let capture = StringConsumer::new();
            let consumer: Arc<dyn Consumer> = capture.clone();
            let codes = dark_lang_diagnostics::code_registry();
            let mut manager = PassManager::new();
            manager.keep_going(true).add(DialectVerifyPass::new().any_target());
            let _ = manager.run(&c.ctx, &mut c.module, &consumer, &codes);
            let report = capture.take();
            // what only the table says (`nop`, `mov x0, x1`, `rdcycle` are aliases it lacks) is a
            // warning; an error here is a false positive
            assert!(!report.contains("error"), "{file}: false positives:\n{report}");
        }
    }
    #[test]
    fn llvm_architectures_are_known() {
        for (arch, target, body) in [
            ("sparc", CpuArch::Sparc64, "nop"),
            ("systemz", CpuArch::SystemZ, "nop"),
            ("avr", CpuArch::Avr, "nop"),
            ("msp430", CpuArch::Msp430, "ret"),
            ("lanai", CpuArch::Lanai, "nop"),
            ("ve", CpuArch::Ve, "nop"),
            ("loongarch", CpuArch::LoongArch64, "add.w r4, r5, r6"),
            ("wasm", CpuArch::Wasm32, "local.get 0\n i32.const 42\n i32.add"),
            ("arm", CpuArch::AArch32, "mov r0, r1"),
            ("arm", CpuArch::AArch32Be, "mov r0, r1"),
        ] {
            clean(&format!("asm.block {arch} {{ {body} }}"), target);
        }
        rejected("asm.block systemz { nop }", CpuArch::AArch64, "guard it with a target check");
        rejected("asm.block arm { mov r0, r99 }", CpuArch::AArch32, "`r99` is not a register");
    }
    #[test]
    fn device_architectures_are_checked_against_their_tables() {
        clean("asm.block ptx ins(b32 $a = %a, b32 $b = %b) outs(b32 $r : i32) {\n  add.s32 $r, $a, $b\n}", CpuArch::X86_64);
        // PTX registers are declared by the program: any `%name` is one
        clean("asm.block ptx ins(%f1 = %a, %f2 = %b) outs(%f3 : i32) {\n  add.s32 %f3, %f1, %f2\n  mov.u32 %f3, %tid.x\n}", CpuArch::X86_64);
        rejected("asm.block ptx ins(f33 $a = %a) { membar.gl }", CpuArch::X86_64, "`f33` is not a register class");
        rejected("asm.block ptx ins($a = %a) { membar.gl }", CpuArch::X86_64, "needs a class");
        rejected("asm.block ptx { add.s32 $r, $a, $b }", CpuArch::X86_64, "`$r` is not declared");
        rejected("asm.block ptx ins(r1 = %a) { membar.gl }", CpuArch::X86_64, "`r1` is not a register");
        rejected("asm.block ptx ins(%r1 = %a, %r1 = %b) { membar.gl }", CpuArch::X86_64, "bound twice");
        // the table's findings are warnings unless strict
        let (report, ok) = verify("asm.block ptx { addd.s32 %r1, %r1, %r1 }", CpuArch::X86_64, DialectVerifyPass::new());
        assert!(ok && report.contains("is not in the instruction table of ptx") && report.contains("add.s32"), "{report}");
        rejected_strict("asm.block ptx { add.s32 %r1, %r2 }", CpuArch::X86_64, "takes");

        clean("asm.block amdgcn { s_endpgm }", CpuArch::X86_64);
        clean("asm.block amdgcn ins(v0 = %a, s2 = %b) outs(v1 : i32) { v_add_f32 v1, v0, vcc }", CpuArch::X86_64);
        clean("asm.block amdgcn ins(vgpr32 $a = %a) outs(vgpr32 $r : i32) { v_mov_b32 $r, $a }", CpuArch::X86_64);
        rejected("asm.block amdgcn ins(q0 = %a) { s_endpgm }", CpuArch::X86_64, "`q0` is not a register");
        rejected("asm.block amdgcn ins(v0 = %a, v0 = %b) { s_endpgm }", CpuArch::X86_64, "bound twice");
        rejected("asm.block amdgcn ins(gp64 $a = %a) { s_endpgm }", CpuArch::X86_64, "`gp64` is not a register class");
        let (report, ok) = verify("asm.block amdgcn { v_ad_f32 v0, v1, v2 }", CpuArch::X86_64, DialectVerifyPass::new());
        assert!(ok && report.contains("is not in the instruction table of amdgcn") && report.contains("did you mean"), "{report}");
    }

    #[test]
    fn spirv_is_checked_against_the_khronos_grammar() {
        // result first, as the SPIR-V assembler writes it, and in the operand order of the grammar
        clean("asm.block spirv ins(%x = %a, %y = %b) outs(%sum : i32) {\n  %int = OpTypeInt 32 1\n  %sum = OpIAdd %int %x %y\n}", CpuArch::X86_64);
        clean("asm.block spirv { OpTypeInt %int, 32, 1\n OpIAdd %int, %r, %int, %int }", CpuArch::X86_64);
        clean("asm.block spirv { %p = OpTypePointer Function %t\n OpStore %p %v\n OpDecorate %v Location 0 }", CpuArch::X86_64);
        rejected("asm.block spirv { %r = OpIAdd %t %a }", CpuArch::X86_64, "takes at least 4");
        rejected("asm.block spirv { %r = OpIAdd %t %a 7 }", CpuArch::X86_64, "operand 4 of `OpIAdd` should be an id");
        rejected("asm.block spirv { %r = OpStore %p %v }", CpuArch::X86_64, "has no result");
        rejected("asm.block spirv { %p = OpTypePointer Fucntion %t }", CpuArch::X86_64, "did you mean `Function`");
        rejected("asm.block spirv { OpStore %p %v %w %x }", CpuArch::X86_64, "takes 2");
        // an unknown opcode is a warning, as an extension may add one
        let (report, ok) = verify("asm.block spirv { %r = OpIAd %t %a %b }", CpuArch::X86_64, DialectVerifyPass::new());
        assert!(ok && report.contains("is not a SPIR-V instruction"), "{report}");
        // and it prints the way it was written
        let wrapped = "func.func @f(%a: i64, %b: i64, %c: i64) {\nasm.block spirv { %r = OpIAdd %t %a %b }\n func.return\n}";
        let c = run_with(wrapped, Arc::new(AsmDialect));
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).unwrap();
        assert!(text.contains("%r = OpIAdd %t %a %b"), "{text}");
    }

    /// LLVM's table says which features an instruction needs, and the target says which it has.
    #[test]
    fn an_instruction_must_exist_on_the_targets_core() {
        let spec = |text: &str| -> dark_lang_features::target::TargetSpec { text.parse().unwrap() };
        let on = |text: &str, src: &str| flatten(&verify_spec(src, spec(text), DialectVerifyPass::new()).0);

        // a SIMD instruction on a target that has no SIMD beyond the baseline
        let fma = "asm.block x86_64 { vfmadd231ps ymm0, ymm1, ymm2, ymm3 }";
        let report = on("x86_64-unknown-linux-gnu", fma);
        assert!(report.contains("`vfmadd231ps` needs `fma`"), "{report}");
        assert!(report.contains("does not have"), "{report}");
        assert!(report.contains("--target x86_64-unknown-linux-gnu:generic,+<feature>"), "{report}");
        // the core, or a feature asked for, has it
        assert!(!on("x86_64-unknown-linux-gnu:haswell", fma).contains("needs"), "haswell has fma");
        assert!(!on("x86_64-unknown-linux-gnu:generic,+fma", fma).contains("needs"));
        assert!(on("x86_64-unknown-linux-gnu:generic,+fma,-fma", fma).contains("needs"), "taken away again");
        // an instruction every core has
        assert!(!on("x86_64-unknown-linux-gnu", "asm.block x86_64 { add rax, rbx }").contains("needs"));

        // AArch64: LSE atomics and the dot product are features, not the baseline
        let atomics = "asm.block aarch64 { ldadd x0, x1, [x2] }";
        assert!(on("aarch64-unknown-linux-gnu", atomics).contains("`ldadd` needs `lse`"));
        assert!(!on("aarch64-apple-darwin:apple-m4", atomics).contains("needs"), "apple-m4 has lse");
        assert!(!on("aarch64-unknown-linux-gnu", "asm.block aarch64 { add x0, x1, x2 }").contains("needs"));

        // device code has a target of its own: nothing is judged against the module's
        assert!(!on("x86_64-unknown-linux-gnu", "asm.block amdgcn { s_endpgm }").contains("needs"));
        // and strictness makes it an error
        let strict = verify_spec(fma, spec("x86_64-unknown-linux-gnu"), DialectVerifyPass::new().strict());
        assert!(!strict.1 && flatten(&strict.0).contains("needs `fma`"));
    }
}
