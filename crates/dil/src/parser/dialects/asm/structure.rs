//! Verifying an `asm.block` for an architecture that has no instruction table (`ptx`, `amdgcn`).
//!
//! There is nothing to look a mnemonic or an operand count up in, so this checks what the text and
//! the block can say by themselves:
//! - `ins`/`outs`: a register is a register of the architecture and not bound twice as an input; a
//!   virtual register (`$a`) has a class, the class exists, and no input name is declared twice;
//! - `clobbers`: registers, or `memory` and the flag registers;
//! - each instruction: the mnemonic is well formed and starts like one of the architecture's (a
//!   warning, as the list of opcodes is not complete), every register named is a register of the
//!   architecture, a virtual one was declared, and a name that looks like a register but is not
//!   one is not taken for a label.
//!
//! The same checks as the blob based verifier where they need no table; operand counts and classes
//! are not checked.

use ahash::AHashMap;

use crate::parser::{
    cst::asm::{AsmArch, AsmArg},
    ir::{
        attr::AttrValue,
        ids::OpId,
        operands::{AsmMem, AsmMemTerm, AsmOperand},
    },
    utils::closest_match,
    verify::{Severity, VerifyCx, report},
};

use super::verify::{BINDING_SYNTAX, SPECIAL_CLOBBERS, binding, has_attr, list_attr, str_attr};

/// The register syntax of the architecture, for the help of a message about a register.
fn register_syntax(arch: &dyn AsmArch) -> &'static str {
    match arch.name() {
        "ptx" => "PTX registers start with `%`: `%r1`, `%rd2`, `%p0`, `%tid.x`; or declare a virtual one with a class: `ins(f32 $a = %a)`",
        "amdgcn" => "AMDGPU registers are `v0`, `s7`, `a3`, ranges like `v[0:3]`, and `vcc`, `exec`, `m0`",
        _ => "write a register of the architecture, or declare a virtual one with a class",
    }
}

/// Checks `ins(...)` and `outs(...)`; returns the virtual registers they declare.
pub(super) fn check_bindings<'m>(cx: &VerifyCx<'m>, block: OpId, arch: &dyn AsmArch) -> AHashMap<&'static str, ()> {
    let mut virtuals = AHashMap::new();
    let mut bound_inputs: Vec<&str> = Vec::new();
    for (key, is_input) in [("inputs", true), ("outputs", false)] {
        for entry in list_attr(cx, block, key).unwrap_or(&[]) {
            let Some((reg, class)) = binding(cx, entry) else { continue };
            if let Some(name) = reg.strip_prefix('$') {
                match class {
                    None => report(
                        cx,
                        block,
                        Severity::Error,
                        format!("the virtual register `${name}` needs a class"),
                        Some(format!("write the class before the name: `{} {} ${name} = ...`", if is_input { "ins(" } else { "outs(" }, class_example(arch))),
                    ),
                    Some(word) if !arch.is_reg_class(word) => report(
                        cx,
                        block,
                        Severity::Error,
                        format!("`{word}` is not a register class of this architecture"),
                        Some(format!("write a class such as `{}`", class_example(arch))),
                    ),
                    Some(_) => {}
                }
                if virtuals.insert(reg, ()).is_some() && is_input {
                    report(cx, block, Severity::Error, format!("`{reg}` is bound twice as an input"), Some("a register holds one input: bind each name once".into()));
                }
            } else {
                if !arch.is_register(reg) {
                    report(cx, block, Severity::Error, format!("`{reg}` is not a register of this architecture"), Some(register_syntax(arch).into()));
                    continue;
                }
                if is_input {
                    if bound_inputs.contains(&reg) {
                        report(cx, block, Severity::Error, format!("the register `{reg}` is bound twice as an input"), Some(format!("a register holds one input: bind each register once. {BINDING_SYNTAX}")));
                    }
                    bound_inputs.push(reg);
                }
            }
        }
    }
    virtuals
}

fn class_example(arch: &dyn AsmArch) -> &'static str {
    match arch.name() {
        "ptx" => "b32",
        "amdgcn" => "vgpr32",
        _ => "gp64",
    }
}

pub(super) fn check_clobbers(cx: &VerifyCx<'_>, block: OpId, arch: &dyn AsmArch) {
    for entry in list_attr(cx, block, "clobbers").unwrap_or(&[]) {
        let AttrValue::Str(name, _) = entry else { continue };
        let name = cx.module().get_string(*name);
        if !arch.is_register(name) && !SPECIAL_CLOBBERS.contains(&name.to_ascii_lowercase().as_str()) {
            report(
                cx,
                block,
                Severity::Error,
                format!("`{name}` cannot be clobbered: it is neither a register of this architecture nor `memory` or a flag register"),
                Some(format!("{}; the specials are {}", register_syntax(arch), SPECIAL_CLOBBERS.join(", "))),
            );
        }
    }
}

fn check_register(cx: &VerifyCx<'_>, inst: OpId, name: &str, arch: &dyn AsmArch, virtuals: &AHashMap<&'static str, ()>) {
    if name.starts_with('$') {
        if !virtuals.contains_key(name) {
            report(
                cx,
                inst,
                Severity::Error,
                format!("the virtual register `{name}` is not declared in `ins(...)` or `outs(...)`"),
                Some(format!("declare it with a class: `ins({} {name} = %v)` for an input or `outs({} {name} : i32)` for a result", class_example(arch), class_example(arch))),
            );
        }
    } else if !arch.is_register(name) {
        report(cx, inst, Severity::Error, format!("`{name}` is not a register of this architecture"), Some(register_syntax(arch).into()));
    }
}

fn check_memory(cx: &VerifyCx<'_>, inst: OpId, mem: &AsmMem, arch: &dyn AsmArch, virtuals: &AHashMap<&'static str, ()>) {
    for term in &mem.terms {
        let id = match term {
            AsmMemTerm::Reg { name, .. } => Some(*name),
            AsmMemTerm::Scaled { reg, .. } => Some(*reg),
            _ => None,
        };
        if let Some(id) = id {
            check_register(cx, inst, cx.module().get_ident(id), arch, virtuals);
        }
    }
}

pub(super) fn check_instruction(cx: &VerifyCx<'_>, inst: OpId, arch: &dyn AsmArch, virtuals: &AHashMap<&'static str, ()>) {
    let module = cx.module();
    let Some(written) = str_attr(cx, inst, "mnemonic") else { return };

    if let Some(problem) = arch.mnemonic_problem(written) {
        let known = arch.known_opcodes();
        let opcode = written.split('.').next().unwrap_or(written);
        let help = closest_match(opcode, known, 2).map(|(nearest, _)| format!("did you mean `{nearest}`?"));
        report(cx, inst, Severity::Warning, problem, help);
    }
    for prefix in list_attr(cx, inst, "prefixes").unwrap_or(&[]) {
        if let AttrValue::Str(p, _) = prefix {
            let p = module.get_string(*p);
            if !arch.is_prefix(p) {
                report(cx, inst, Severity::Error, format!("`{p}` is not an instruction prefix of this architecture"), Some("this architecture has no instruction prefixes".into()));
            }
        }
    }

    let payload = module.op(inst).payload;
    let operands: &[AsmOperand] = if payload.is_valid() {
        module.asm_operands.get(payload.to_u32s().0 as usize).map_or(&[], |b| &b[..])
    } else {
        &[]
    };
    let args: Vec<AsmArg<'_>> = operands
        .iter()
        .map(|o| match o {
            AsmOperand::Reg(id, _) => AsmArg::Reg(module.get_ident(*id)),
            AsmOperand::Imm { .. } => AsmArg::Int,
            AsmOperand::Real { .. } => AsmArg::Real,
            AsmOperand::Str(..) => AsmArg::Str,
            AsmOperand::Label(id, _) | AsmOperand::SymbolicImm(id) => AsmArg::Word(module.get_ident(*id)),
            AsmOperand::SymbolRef(path) if path.len() == 1 => AsmArg::Word(module.get_ident(path[0].0)),
            _ => AsmArg::Other,
        })
        .collect();
    if let Some(problem) = arch.operand_problem(written, &args, has_attr(cx, inst, "result_first")) {
        report(cx, inst, Severity::Error, problem, None);
    }
    for operand in operands {
        match operand {
            AsmOperand::Reg(id, _) => check_register(cx, inst, module.get_ident(*id), arch, virtuals),
            AsmOperand::RegList(regs) => {
                for (id, _) in regs {
                    check_register(cx, inst, module.get_ident(*id), arch, virtuals);
                }
            }
            AsmOperand::Mem(mem) => check_memory(cx, inst, mem, arch, virtuals),
            _ => {}
        }
    }
}
