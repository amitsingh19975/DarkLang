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
use dark_lang_common::index::Index as _;
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    errors::{
        Diag,
        diganostic_error::{
            AsmBoundTwice, AsmCannotClobber, AsmClassConflict, AsmClassMissing, AsmDuplicateLabel,
            AsmImmediateRange, AsmNoArch, AsmNotPrefix, AsmNotRegister, AsmOperandCount,
            AsmOperandWrong, AsmUndeclaredVirtual, AsmUnknownClass, AsmUnknownMnemonic,
            AsmValueNotRegister, AsmWrongArch, InstructionNeedsFeature, RegisterTooNarrow,
            UnknownCore,
        },
    },
};
use dark_lang_isa::{Given, Isa, OperandCheck};

use super::{AsmDialect, structure};
use crate::parser::{
    cst::asm::{AsmArch, AsmArchs},
    dialects::asm::arch::IsaArch,
    ir::{
        attr::AttrValue,
        ids::OpId,
        operands::{AsmMem, AsmMemTerm, AsmOperand},
    },
    pass::PassLoc,
    utils::closest_match,
    verify::{DialectVerify, Severity, VerifyCx, report_diag, with_detail},
};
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
    "memory", "cc", "nzcv", "fpsr", "fpcr", "eflags", "flags", "mxcsr", "fflags", "frm", "vl",
    "vtype",
];

/// The core the instructions of `block` are judged against, when there is one: the module's target
/// for host code, with the block's own `cpu` attribute (`asm.block x86_64 attributes {cpu =
/// "haswell"}`, code that runs only where the core is, picked at run time) taking the place of the
/// module's core; device code (`ptx`, `amdgcn`) has no core but the one its `cpu` names
/// (`attributes {cpu = "gfx942"}`), as the module's target is the host's. An unknown `cpu` is
/// reported, with the nearest name LLVM has.
fn block_core(
    cx: &VerifyCx<'_>,
    block: OpId,
    arch_name: &str,
) -> Option<dark_lang_features::target::TargetSpec> {
    use dark_lang_features::target::TargetSpec;
    let module = cx.module();
    let target = &module.target;
    let chip = str_attr(cx, block, "cpu");
    let (arch, triple) = match arch_name {
        "ptx" => (CpuArch::Nvptx64, "nvptx64-nvidia-cuda".to_owned()),
        "amdgcn" => (CpuArch::Amdgcn, "amdgcn-amd-amdhsa".to_owned()),
        host => match arch_matches(host, target.arch()) {
            Some(true) => (target.arch(), target.triple.llvm_string()),
            // not the target's (an architecture that survived without a guard is reported elsewhere)
            _ => return None,
        },
    };
    let Some(chip) = chip else {
        // host code is the module's core; device code has none until a `cpu` names it
        return if matches!(arch_name, "ptx" | "amdgcn") {
            None
        } else {
            Some(target.clone())
        };
    };
    if !dark_lang_features::target_features::knows_cpu(arch, chip) {
        let names = dark_lang_features::target_features::cpu_names(arch);
        let mut help = AnnotatedString::builder();
        if let Some((nearest, _)) = closest_match(chip, &names, 3) {
            help = help
                .plain("did you mean ")
                .code(nearest.to_owned())
                .plain("?\n");
        }
        help = help
            .emphasis("cores include  ")
            .plain(names.iter().copied().take(8).collect::<Vec<_>>().join(", "));
        let mut diag = UnknownCore::diag(chip, arch_name);
        diag.help = Some(help.build());
        report_diag(cx, block, Severity::Error, diag);
        return None;
    }
    format!("{triple}:{chip}").parse::<TargetSpec>().ok()
}

/// Whether the host-family asm architecture `name` is the one `target` runs; `None` for device
/// code (`ptx`, `amdgcn`, `spirv`), which has a target of its own that the module does not name.
fn arch_matches(name: &str, target: CpuArch) -> Option<bool> {
    Some(match name {
        "aarch64" => matches!(
            target,
            CpuArch::AArch64 | CpuArch::AArch64Be | CpuArch::Arm64_32
        ),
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
    clause.split('|').any(|alternative| {
        alternative
            .split('&')
            .all(|feature| target.feature(feature) != Some(false))
    })
}

/// What the target lacks for an instruction no form of which is available: the ways to get it,
/// each a set of features to add (the plainest first).
struct Missing {
    options: Vec<Vec<String>>,
}

/// What the target lacks, when no form of the instruction is available; `None` when some form is.
/// A form needs a feature from each clause it fails; the way to meet a clause is its plainest
/// alternative, so an option is those picks together.
fn missing_requirement(
    target: &dark_lang_features::target::TargetSpec,
    isa: &Isa<'static>,
    forms: &[usize],
) -> Option<Missing> {
    let mut options: Vec<Vec<String>> = Vec::new();
    for &form in forms {
        let mut option: Vec<String> = Vec::new();
        for clause in isa.instrs[form]
            .features
            .iter()
            .copied()
            .filter(|clause| !clause_holds(target, clause))
        {
            let plainest = clause
                .split('|')
                .min_by_key(|alt| alt.split('&').count())
                .unwrap_or(clause);
            for feature in plainest.split('&') {
                if target.feature(feature) != Some(true) && !option.iter().any(|f| f == feature) {
                    option.push(feature.to_owned());
                }
            }
        }
        if option.is_empty() {
            return None;
        }
        option.sort();
        if !options.contains(&option) {
            options.push(option);
        }
    }
    // the plainest way first: the fewest features, then the one most cores have (the older, better
    // known feature), so the suggestion is `fma` and not an AVX-512 extension that implies it
    let arch = target.arch();
    let reach = |option: &Vec<String>| {
        let names: Vec<&str> = option.iter().map(String::as_str).collect();
        dark_lang_features::target_features::cores_with(arch, &names).len()
    };
    let mut keyed: Vec<(usize, usize, Vec<String>)> = options
        .into_iter()
        .map(|o| (o.len(), usize::MAX - reach(&o), o))
        .collect();
    keyed.sort();
    Some(Missing {
        options: keyed.into_iter().map(|(_, _, o)| o).collect(),
    })
}

/// The finding for an instruction the target cannot run, written to be read: a short message, and
/// help that says where the target stands, what would do, and three ways to get there, with the
/// names, the commands and the headings each in their own style.
fn unavailable_message(
    mnemonic: &str,
    target: &dark_lang_features::target::TargetSpec,
    missing: &Missing,
) -> Diag {
    let plainest = &missing.options[0];
    let mut diag = InstructionNeedsFeature::diag(mnemonic, &plainest.join(" and "));

    let triple = target.triple.llvm_string();
    let core = target.cpu.as_str();
    let wanted: Vec<&str> = plainest.iter().map(String::as_str).collect();
    let mut cores = dark_lang_features::target_features::cores_with(target.arch(), &wanted);
    // the names people know first: LLVM also lists aliases (`core_2nd_gen_avx`, `corei7-avx`)
    cores.sort_by_key(|name| name.contains('_') || name.starts_with("core"));
    let feature_list = plainest
        .iter()
        .map(|f| format!("+{f}"))
        .collect::<Vec<_>>()
        .join(",");
    let guard = plainest
        .iter()
        .map(|f| format!("feature = \"{f}\""))
        .collect::<Vec<_>>()
        .join(", ");

    let mut h = AnnotatedString::builder()
        .strong("target  ")
        .code(triple.clone())
        .dimmed(format!("  ·  core {core}\n"));
    if missing.options.len() > 1 {
        h = h.plain("\n").strong("needs one of\n");
        for (i, option) in missing.options.iter().take(4).enumerate() {
            h = h.plain("  ");
            for (k, feature) in option.iter().enumerate() {
                if k > 0 {
                    h = h.dimmed(" + ");
                }
                h = h.identifier(feature.clone());
            }
            h = if i == 0 {
                h.dimmed("   ← simplest\n")
            } else {
                h.plain("\n")
            };
        }
        if missing.options.len() > 4 {
            h = h.dimmed(format!("  … and {} more\n", missing.options.len() - 4));
        }
    }
    h = h.plain("\n").strong("three ways out\n");
    h = h
        .strong("  1 ")
        .emphasis("use a core that has it\n")
        .plain("    ")
        .code(format!(
            "--target {triple}:{}",
            cores.first().copied().unwrap_or("<core>")
        ))
        .plain("\n");
    if cores.len() > 1 {
        h = h.dimmed(format!(
            "    also: {}\n",
            cores
                .iter()
                .skip(1)
                .take(3)
                .copied()
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    h = h
        .strong("  2 ")
        .emphasis("switch the feature on for this core\n")
        .plain("    ")
        .code(format!("--target {triple}:{core},{feature_list}"))
        .plain("\n");
    h = h
        .strong("  3 ")
        .emphasis("keep the code for targets that have it\n")
        .plain("    wrap the block in ")
        .code(format!("target.if {{{guard}}} {{ ... }}"))
        .plain("\n    or tag its function ")
        .code(format!("#{{target = {{{guard}}}}}"));
    diag.help = Some(h.build());
    diag
}

/// What to say about a register that does not exist: the nearest real one, and how they look.
fn register_help(arch: &IsaArch, name: &str) -> String {
    let names = arch.register_names();
    let mut help = String::new();
    if let Some((nearest, _)) = closest_match(&name.to_ascii_lowercase(), &names, 2) {
        help.push_str(&format!("did you mean `{nearest}`? "));
    }
    let sample: Vec<&str> = names
        .iter()
        .copied()
        .step_by((names.len() / 6).max(1))
        .take(6)
        .collect();
    help.push_str(&format!(
        "registers of this architecture are written like {}",
        sample.join(", ")
    ));
    help
}

/// The syntax of a binding, for the messages about `ins(...)` and `outs(...)`.
pub(super) const BINDING_SYNTAX: &str = "bind a register with `ins(x0 = %a)` and read one back with `outs(x0 : i64)`; let the allocator choose with a class and a name: `ins(gp64 $a = %a)`, `outs(gp64 $r : i64)`";

/// Whether the op has the attribute `key`, whatever its value.
pub(super) fn has_attr(cx: &VerifyCx<'_>, op: OpId, key: &str) -> bool {
    let module = cx.module();
    let key = module.attr_key(key);
    match cx.ctx().get_attr(module.op(op).attrs) {
        Some(AttrValue::Dict(items, _)) => items.iter().any(|(k, _)| *k == key),
        _ => false,
    }
}

pub(super) fn str_attr(cx: &VerifyCx<'_>, op: OpId, key: &str) -> Option<&'static str> {
    let module = cx.module();
    let key = module.attr_key(key);
    match cx.ctx().get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => match cx
            .ctx()
            .get_attr(items.iter().find(|(k, _)| *k == key)?.1)?
        {
            AttrValue::Str(s, _) => Some(module.get_string(*s)),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn list_attr<'c>(cx: &'c VerifyCx<'_>, op: OpId, key: &str) -> Option<&'c [AttrValue]> {
    let module = cx.module();
    let key = module.attr_key(key);
    match cx.ctx().get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => match cx
            .ctx()
            .get_attr(items.iter().find(|(k, _)| *k == key)?.1)?
        {
            AttrValue::List(items, _) => Some(items.as_slice()),
            _ => None,
        },
        _ => None,
    }
}

/// `(reg, class)` of one entry of `inputs` or `outputs`.
pub(super) fn binding(
    cx: &VerifyCx<'_>,
    entry: &AttrValue,
) -> Option<(&'static str, Option<&'static str>)> {
    let module = cx.module();
    let AttrValue::Dict(fields, _) = entry else {
        return None;
    };
    let get = |name: &str| -> Option<&'static str> {
        let key = module.attr_key(name);
        match cx
            .ctx()
            .get_attr(fields.iter().find(|(k, _)| *k == key)?.1)?
        {
            AttrValue::Str(s, _) => Some(module.get_string(*s)),
            _ => None,
        }
    };
    Some((get("reg")?, get("class")))
}

/// Whether `op` is in a private function that nothing reaches.
fn in_dead_function(cx: &VerifyCx<'_>, op: OpId) -> bool {
    let module = cx.module();
    let mut at = op;
    // up to the function that holds it
    let func = loop {
        let parent = module.op(at).parent;
        if !parent.is_valid() {
            return false;
        }
        let region = module.block(parent).parent;
        let owner = module.region(region).parent;
        if !owner.is_valid() {
            return false;
        }
        if module.get_string(module.op(owner).name) == "func.func" {
            break owner;
        }
        at = owner;
    };
    crate::parser::passes::find_dead(module, cx.ctx(), module.root).contains(&func)
}

/// What goes in or out of a block is bound to registers, so it must be a value a register holds. A memref or a struct is not: the error says what to do instead.
fn check_values_fit_registers(cx: &VerifyCx<'_>, block: OpId) {
    use crate::parser::ir::types::Type;
    let (module, ctx) = (cx.module(), cx.ctx());
    let data = module.op(block);
    let values = data
        .operands
        .iter()
        .map(|u| ("input", u.value))
        .chain(data.results.iter().map(|(v, _)| ("output", *v)));
    for (what, value) in values {
        let ty = module.value(value).ty;
        let hint = match ctx.get_type(ty.base()) {
            Some(Type::Memref { .. } | Type::Unranked { memref: true, .. }) => {
                "take its address with memref.extract_aligned_pointer_as_index and bind that"
            }
            Some(Type::Aggregate { .. } | Type::Array { .. }) => {
                "bind its fields one at a time (struct.extract, array.extract), or put it in memory and bind the address"
            }
            Some(Type::Tensor { .. } | Type::Unranked { .. } | Type::Complex(_) | Type::Func(_)) => {
                "bind numbers or pointers made from it"
            }
            _ => continue,
        };
        let mut shown = String::new();
        let _ = crate::parser::ir::dumper::Writer::new(&mut shown).write_type(ctx, module, ty);
        report_diag(cx, block, Severity::Error, AsmValueNotRegister::diag(what, &shown, hint));
    }
}

fn verify_block(cx: &VerifyCx<'_>, block: OpId) {
    let (check_target, strict) = (cx.options().check_target, cx.options().strict_table);
    let diagnostics = cx.diagnostics();
    let module = cx.module();
    let Some(arch_name) = str_attr(cx, block, "arch") else {
        report_diag(cx, block, Severity::Error, AsmNoArch::diag());
        return;
    };

    // an architecture that is not the target's survived target folding: it was not guarded
    if check_target && !is_target_arch(arch_name, module.target.arch()) {
        // (not in a private function nothing reaches: `symbol-dce` removes it, and it is not the program's)
        if in_dead_function(cx, block) {
            return;
        }
        report_diag(
            cx,
            block,
            Severity::Error,
            AsmWrongArch::diag(arch_name, &module.target.arch().to_string()),
        );
        return;
    }

    let archs = cx.ctx().extension::<AsmArchs>();
    let Some(arch) = archs.get(arch_name) else {
        diagnostics.error_at(
            block,
            format!(
                "unknown architecture `{arch_name}`; known: {}",
                archs.names().join(", ")
            ),
        );
        return;
    };
    check_values_fit_registers(cx, block);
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

    // the core the instructions are judged against, when it is known
    let core = block_core(cx, block, arch_name);

    let Some(&region) = module.op(block).regions.first() else {
        return;
    };
    if table.is_none() {
        structure::check_block(cx, block, arch.as_ref(), region);
    }
    let mut labels: AHashMap<&str, OpId> = AHashMap::new();
    for &b in &module.region(region).blocks {
        for op in module.block_ops(b) {
            match module.get_string(module.op(op).name) {
                "asm.inst" => match table {
                    Some((isa_arch, isa)) => check_instruction(
                        cx,
                        op,
                        arch.as_ref(),
                        isa_arch,
                        isa,
                        &virtuals,
                        strict,
                        core.as_ref(),
                    ),
                    None => structure::check_instruction(cx, op, arch.as_ref(), &plain_virtuals),
                },
                "asm.label" => {
                    // numeric labels are local and may be defined again (`1:` ... `1b`, `1f`)
                    if let Some(name) =
                        str_attr(cx, op, "name").filter(|n| !n.bytes().all(|b| b.is_ascii_digit()))
                    {
                        if labels.insert(name, op).is_some() {
                            let first = labels.get(name).copied();
                            cx.diagnostics()
                                .error_with(op, AsmDuplicateLabel::diag(name), |b| match first {
                                    Some(first) if first != op => {
                                        b.expected_at_loc(PassLoc::Op(first), "first defined here")
                                    }
                                    _ => b,
                                });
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
fn check_bindings(
    cx: &VerifyCx<'_>,
    block: OpId,
    arch: &IsaArch,
    isa: &Isa<'static>,
) -> AHashMap<&'static str, usize> {
    let _diagnostics = cx.diagnostics();
    let mut virtuals = AHashMap::new();
    let mut bound_inputs: Vec<&str> = Vec::new();

    for (key, is_input) in [("inputs", true), ("outputs", false)] {
        for (position, entry) in list_attr(cx, block, key).unwrap_or(&[]).iter().enumerate() {
            let Some((reg, class)) = binding(cx, entry) else {
                continue;
            };
            // the type of what is bound: the operand an `ins` entry takes, the result an `outs` entry is
            let ty = {
                let op = cx.module().op(block);
                if is_input {
                    op.operands
                        .get(position)
                        .map(|u| cx.module().value(u.value).ty)
                } else {
                    op.results
                        .get(position)
                        .map(|(v, _)| cx.module().value(*v).ty)
                }
            };
            if let Some(name) = reg.strip_prefix('$') {
                let Some(word) = class else {
                    let diag = AsmClassMissing::diag(&format!("${name}"));
                    report_diag(
                        cx,
                        block,
                        Severity::Error,
                        with_detail(diag, format!("classes: {}", arch.class_words().join(", "))),
                    );
                    continue;
                };
                let Some(index) = arch.blob_class(word).and_then(|c| isa.reg_class_index(c)) else {
                    let diag = with_detail(
                        AsmUnknownClass::diag(word),
                        format!(
                            "the classes of this architecture: {}",
                            arch.class_words().join(", ")
                        ),
                    );
                    report_diag(cx, block, Severity::Error, diag);
                    continue;
                };
                if let Some(ty) = ty {
                    check_width(cx, block, reg, class_bits(isa.reg_classes[index].name), ty);
                }
                // an `outs` entry may name a virtual register an `ins` entry declared
                match virtuals.insert(reg, index) {
                    Some(previous) if is_input && previous != index => {
                        report_diag(
                            cx,
                            block,
                            Severity::Error,
                            with_detail(AsmClassConflict::diag(reg), BINDING_SYNTAX),
                        );
                    }
                    Some(_) if is_input => {
                        report_diag(cx, block, Severity::Error, AsmBoundTwice::diag(reg));
                    }
                    _ => {}
                }
            } else {
                if !arch.is_register(reg) {
                    report_diag(
                        cx,
                        block,
                        Severity::Error,
                        with_detail(AsmNotRegister::diag(reg), register_help(arch, reg)),
                    );
                    continue;
                }
                if let Some(ty) = ty {
                    check_width(cx, block, reg, register_bits(isa, reg), ty);
                }
                if is_input {
                    if bound_inputs.contains(&reg) {
                        report_diag(cx, block, Severity::Error, AsmBoundTwice::diag(reg));
                    }
                    bound_inputs.push(reg);
                }
            }
        }
    }
    virtuals
}

/// The width a register class holds, from its name: the first run of digits (`GPR64`, `GR32_NOREX`,
/// `VReg_128`). `None` for a class that names none (`GPR` on RISC-V is as wide as the machine).
fn class_bits(class: &str) -> Option<u32> {
    // PowerPC names its classes by size in bytes: `G8RC` and `F8RC` hold 64 bits, `F4RC` 32
    if class.starts_with("G8RC") || class.starts_with("F8RC") {
        return Some(64);
    }
    if class.starts_with("F4RC") {
        return Some(32);
    }
    let start = class.find(|c: char| c.is_ascii_digit())?;
    class[start..]
        .split(|c: char| !c.is_ascii_digit())
        .next()?
        .parse()
        .ok()
}

/// The widest class the register is in, in bits; `None` when it is in none that says (or is not
/// in the table under that name: NEON's `v0` is stored as `q0`, `d0`, ...).
fn register_bits(isa: &Isa<'static>, reg: &str) -> Option<u32> {
    isa.reg_classes
        .iter()
        .filter(|class| class.regs.iter().any(|r| r.eq_ignore_ascii_case(reg)))
        .filter_map(|class| class_bits(class.name))
        .max()
}

/// How many bits a value of the type takes, when it is a plain scalar.
fn type_bits(
    ctx: &crate::parser::ir::context::Context,
    ty: crate::parser::ir::ids::TypeId,
) -> Option<u32> {
    use crate::parser::ir::types::Type;
    match ctx.get_type(ty)? {
        Type::Integer(bits) => Some(*bits),
        Type::Float(kind) => Some(kind.width()),
        _ => None,
    }
}

/// A value must fit the register it is bound to: `i64` in `w0` (32 bits) loses half of it. A value
/// narrower than the register is fine (the rest is the block's to ignore).
fn check_width(
    cx: &VerifyCx<'_>,
    block: OpId,
    reg: &str,
    reg_bits: Option<u32>,
    ty: crate::parser::ir::ids::TypeId,
) {
    let (Some(have), Some(want)) = (reg_bits, type_bits(cx.ctx(), ty)) else {
        return;
    };
    if want <= have {
        return;
    }
    let mut shown = String::new();
    let _ =
        crate::parser::ir::dumper::Writer::new(&mut shown).write_type(cx.ctx(), cx.module(), ty);
    report_diag(
        cx,
        block,
        Severity::Error,
        RegisterTooNarrow::diag(reg, have, &shown, want),
    );
}

fn check_clobbers(cx: &VerifyCx<'_>, block: OpId, arch: &IsaArch) {
    for entry in list_attr(cx, block, "clobbers").unwrap_or(&[]) {
        let AttrValue::Str(name, _) = entry else {
            continue;
        };
        let name = cx.module().get_string(*name);
        if !arch.is_register(name)
            && !SPECIAL_CLOBBERS.contains(&name.to_ascii_lowercase().as_str())
        {
            let diag = with_detail(
                AsmCannotClobber::diag(name),
                format!("the specials are {}", SPECIAL_CLOBBERS.join(", ")),
            );
            report_diag(cx, block, Severity::Error, diag);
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
                report_diag(cx, inst, Severity::Error, AsmUndeclaredVirtual::diag(name));
                Given::AliasReg
            }
        };
    }
    if arch.isa().is_valid_reg(name) {
        // `v0.8b`: which class a vector register is in depends on its arrangement, which the blob
        // keeps in the mnemonic (`cnt.8b`), not on the register
        if name.contains('.') {
            Given::AliasReg
        } else {
            Given::Reg(name)
        }
    } else if arch.is_alias(name) {
        Given::AliasReg
    } else {
        report_diag(
            cx,
            inst,
            Severity::Error,
            with_detail(AsmNotRegister::diag(name), register_help(arch, name)),
        );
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
    core: Option<&dark_lang_features::target::TargetSpec>,
) {
    let (module, _diagnostics) = (cx.module(), cx.diagnostics());
    // what only the table says: an error when strict, a warning otherwise
    let severity = if strict {
        Severity::Error
    } else {
        Severity::Warning
    };
    // the forms of an instruction, as the help for a message about it
    let forms_help = |key: &str| -> Option<String> {
        let forms = isa.describe_forms(key, 6);
        (!forms.is_empty())
            .then(|| format!("forms in the instruction table:\n  {}", forms.join("\n  ")))
    };
    let Some(written) = str_attr(cx, inst, "mnemonic") else {
        return;
    };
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
                report_diag(
                    cx,
                    inst,
                    Severity::Error,
                    with_detail(AsmNotPrefix::diag(p), help),
                );
            }
        }
    }

    // the operands, as the check wants them
    let payload = module.op(inst).payload;
    let operands: &[AsmOperand] = if payload.is_valid() {
        module
            .asm_operands
            .get(payload.to_u32s().0 as usize)
            .map_or(&[], |b| &b[..])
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
                    report_diag(
                        cx,
                        inst,
                        Severity::Error,
                        with_detail(AsmNotRegister::diag(name), register_help(isa_arch, name)),
                    );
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
    let with_arrangement = arrangement.map(|a| format!("{mnemonic}.{a}"));
    let base = mnemonic.split('.').next().unwrap_or(&mnemonic);
    let key = [
        with_arrangement.as_deref(),
        Some(mnemonic.as_str()),
        Some(base),
    ]
    .into_iter()
    .flatten()
    .find(|k| !isa.forms(k).is_empty());

    let Some(key) = key else {
        // The table has no entry. That is a mistake or an assembler alias (`rdcycle`, `mov` for an
        // `orr`): the table lists encodings, not aliases, so this cannot be an error.
        let known: Vec<&str> = isa.mnemonics().collect();
        let nearest = closest_match(&mnemonic, &known, 2).map(|(nearest, _)| nearest);
        let mut diag = AsmUnknownMnemonic::diag(written, arch.name());
        if let Some(n) = nearest {
            diag = with_detail(diag, format!("did you mean `{n}`?"));
            if let Some(forms) = forms_help(n) {
                diag = with_detail(diag, forms);
            }
        }
        // the mnemonic is the first thing on the line: offer the nearest one in its place
        let fix = nearest.and_then(|n| {
            let span = module.op(inst).name_span;
            span.is_valid()
                .then(|| module.get_token_span(span))
                .and_then(|t| {
                    crate::parser::utils::replace_tokens_fix(
                        module,
                        t.start_index(),
                        t.start_index(),
                        n,
                        format!("write `{n}`, the closest mnemonic in the table"),
                    )
                })
        });
        match severity {
            Severity::Error => cx.diagnostics().error_with(inst, diag, |b| b.fixes(fix)),
            Severity::Warning => cx.diagnostics().warning_with(inst, diag, |b| b.fixes(fix)),
        }
        return;
    };

    // the instruction must exist on the target's core: LLVM's table says which features it needs
    if let Some(target) = core {
        if let Some(missing) = missing_requirement(target, isa, isa.forms(key)) {
            report_diag(
                cx,
                inst,
                severity,
                unavailable_message(written, target, &missing),
            );
        }
    }

    // an instruction may be written without its operands when they are implicit (`ret`, `movsb`)
    if given.is_empty() {
        return;
    }
    // immediates, written plain or as the displacement of a memory operand
    if let Some(problem) = immediate_problem(cx, isa, key, operands) {
        let (position, lo, hi, value, step) = problem;
        report_diag(
            cx,
            inst,
            severity,
            AsmImmediateRange::diag(&mnemonic, position, &value, &lo, &hi, &step),
        );
        return;
    }
    match isa.check_operands(key, &given) {
        OperandCheck::Ok | OperandCheck::UnknownMnemonic => {}
        OperandCheck::Arity { counts } => {
            let wanted = counts
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(" or ");
            let mut diag = AsmOperandCount::diag(written, &wanted, given.len());
            if let Some(forms) = forms_help(key) {
                diag = with_detail(diag, forms);
            }
            report_diag(cx, inst, severity, diag);
        }
        OperandCheck::Mismatch { position, wanted } => {
            let mut diag = AsmOperandWrong::diag(position + 1, written, &wanted.to_string());
            if let Some(forms) = forms_help(key) {
                diag = with_detail(diag, forms);
            }
            report_diag(cx, inst, severity, diag);
        }
    }
}

/// The first integer of an instruction that does not fit: its operand number, the bounds, the
/// value and the note on steps. Memory operands count for each term; one with a scaled, shifted or
/// symbolic term is not understood well enough to line up with a form, and nothing is checked.
fn immediate_problem(
    cx: &VerifyCx<'_>,
    isa: &Isa<'static>,
    key: &str,
    operands: &[AsmOperand],
) -> Option<(usize, String, String, String, String)> {
    let module = cx.module();
    let (mut flat, mut values, mut at) = (0usize, Vec::new(), Vec::new());
    let mut last_reg: Option<&str> = None;
    for (n, o) in operands.iter().enumerate() {
        match o {
            AsmOperand::Reg(id, _) => {
                flat += 1;
                last_reg = Some(module.get_ident(*id));
            }
            AsmOperand::Imm { id, neg, .. } => {
                flat += 1;
                values.push(module.get_int(*id).map(|v| if *neg { -v } else { v })?);
                at.push(n + 1);
            }
            AsmOperand::Mem(mem) => {
                for term in &mem.terms {
                    flat += 1;
                    match term {
                        AsmMemTerm::Reg { neg: false, .. } => {}
                        AsmMemTerm::Imm { value, neg, .. } => {
                            values.push(module.get_int(*value).map(|v| if *neg { -v } else { v })?);
                            at.push(n + 1);
                        }
                        _ => return None,
                    }
                }
            }
            // `add x0, x1, x2, lsl #3`: a shift is less than the width of the register it shifts
            AsmOperand::Shift {
                kind,
                amount: Some(amount),
                ..
            } => {
                let kind = module.get_ident(*kind).to_ascii_lowercase();
                let (Some(reg), true) = (
                    last_reg,
                    matches!(kind.as_str(), "lsl" | "lsr" | "asr" | "ror"),
                ) else {
                    continue;
                };
                let (Some(bits), Some(value)) = (register_bits(isa, reg), module.get_int(*amount))
                else {
                    continue;
                };
                if !(0..i128::from(bits)).contains(&value) {
                    return Some((
                        n + 1,
                        "0".into(),
                        (bits - 1).to_string(),
                        value.to_string(),
                        String::new(),
                    ));
                }
            }
            AsmOperand::Shift { .. } => {}
            _ => return None,
        }
    }
    if values.is_empty() {
        return None;
    }
    let (i, range, value) = isa.immediate_out_of_range(key, flat, &values)?;
    let (lo, hi) = range.bounds();
    let step = if range.scale_log2 > 0 {
        format!(", in steps of {}", 1u32 << range.scale_log2)
    } else {
        String::new()
    };
    Some((
        at[i],
        lo.to_string(),
        hi.to_string(),
        value.to_string(),
        step,
    ))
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
fn check_memory(
    cx: &VerifyCx<'_>,
    inst: OpId,
    mem: &AsmMem,
    arch: &IsaArch,
    virtuals: &AHashMap<&'static str, usize>,
) {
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
        verify_spec(
            src,
            dark_lang_features::target::TargetSpec::new(TargetTriple::new(
                target,
                OperatingSystem::Linux,
            )),
            pass,
        )
    }

    fn verify_spec(
        src: &str,
        spec: dark_lang_features::target::TargetSpec,
        pass: DialectVerifyPass,
    ) -> (String, bool) {
        // the statements go in a function whose parameters are the values the blocks bind
        let wrapped =
            format!("func.func @f(%a: i64, %b: i64, %c: i64) {{\n{src}\n func.return\n}}");
        let mut c = run_with(&wrapped, Arc::new(AsmDialect));
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        c.module.target = spec;
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut manager = PassManager::new();
        manager.add(pass);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        (capture.take(), ok)
    }

    /// The report as one line of words: the renderer wraps long text and draws boxes around help.
    fn flatten(report: &str) -> String {
        report
            .chars()
            .map(|c| {
                if "│╭╮╰╯─┤├┆┌┐└┘┬┴┼╎`".contains(c) {
                    ' '
                } else {
                    c
                }
            })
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
        let (flat, needle_plain) = (flatten(&report), needle.replace('`', ""));
        assert!(
            flat.contains(&needle_plain),
            "wanted `{needle}` in:\n{report}"
        );
    }

    /// The report of verifying a whole program (not one wrapped function) for an aarch64 target.
    fn verify_program(src: &str) -> (String, bool) {
        let mut c = run_with(src, Arc::new(AsmDialect));
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        c.module.target = dark_lang_features::target::TargetSpec::new(TargetTriple::new(
            CpuArch::AArch64,
            OperatingSystem::Linux,
        ));
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut manager = PassManager::new();
        manager.add(DialectVerifyPass::new());
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        (capture.take(), ok)
    }

    #[test]
    fn a_memref_or_a_struct_cannot_be_bound_to_a_register() {
        let said = |params: &str, body: &str| {
            let src = format!("func.func @f({params}) -> i64 {{\n {body}\n func.return %r : i64\n}}");
            let (report, ok) = verify_program(&src);
            (flatten(&report), ok)
        };
        let (report, ok) = said(
            "%m: memref<4xi64>",
            "%r = asm.block aarch64 ins(x0 = %m) outs(x0 : i64) {\n add x0, x0, #1\n }",
        );
        assert!(!ok && report.contains("memref<4xi64>") && report.contains("memref.extract_aligned_pointer_as_index"), "{report}");
        let (report, ok) = said(
            "%s: struct<a: i64, b: i64>",
            "%r = asm.block aarch64 ins(x0 = %s) outs(x0 : i64) {\n add x0, x0, #1\n }",
        );
        assert!(!ok && report.contains("struct.extract"), "{report}");
        // numbers, pointers and vectors are fine
        let (report, ok) = said(
            "%p: !llvm.ptr, %v: vector<4xf32>, %q: f64",
            "%r = asm.block aarch64 ins(x0 = %p) outs(x0 : i64) {\n add x0, x0, #1\n }",
        );
        assert!(ok, "{report}");
    }

    #[test]
    fn another_architectures_asm_is_an_error_unless_its_function_is_dead() {
        // a public function, and a private one that is called: both are the program's
        let (report, ok) = verify_program("func.func @f() {\n asm.block x86_64 { nop }\n func.return\n}");
        assert!(!ok && flatten(&report).contains("x86_64"), "{report}");
        let (report, ok) = verify_program(
            "func.func private @g() {\n asm.block x86_64 { nop }\n func.return\n}\nfunc.func @f() {\n func.call @g() : () -> ()\n func.return\n}",
        );
        assert!(!ok, "{report}");
        // a private one nothing reaches is removed by `symbol-dce`: not an error
        let (report, ok) = verify_program(
            "func.func private @dead() {\n asm.block x86_64 { nop }\n func.return\n}\nfunc.func @f() {\n func.return\n}",
        );
        assert!(ok, "{report}");
    }

    #[test]
    fn valid_blocks_pass() {
        clean(
            "%sum = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) clobbers(x9, nzcv) volatile {\n  adds x0, x0, x1\n}",
            CpuArch::AArch64,
        );
        clean(
            "%r = asm.block aarch64 ins(gp64 $a = %a, gp64 $b = %b) outs(gp64 $r : i64) {\n  add $r, $a, $b\n}",
            CpuArch::AArch64,
        );
        clean("asm.block aarch64 { nop }", CpuArch::AArch64);
        clean(
            "%lo, %hi = asm.block x86_64 outs(eax : i32, edx : i32) volatile { rdtsc }",
            CpuArch::X86_64,
        );
        clean(
            "asm.block x86_64 clobbers(flags, memory, cc) {\n  mov rax, rbx\n}",
            CpuArch::X86_64,
        );
    }

    #[test]
    fn a_block_for_another_architecture_is_a_mistake_unless_the_target_is_ignored() {
        let src = "asm.block x86_64 { nop }";
        rejected(src, CpuArch::AArch64, "put the block in a `target.if`");
        let (_, ok) = verify(src, CpuArch::AArch64, DialectVerifyPass::new().any_target());
        assert!(ok, "checked against its own architecture instead");
    }

    #[test]
    fn mnemonics_registers_and_counts() {
        // registers that do not exist are errors
        rejected(
            "asm.block aarch64 { add x0, x99, x1 }",
            CpuArch::AArch64,
            "`x99` is not a register",
        );
        rejected(
            "asm.block x86_64 { mov rax, r99 }",
            CpuArch::X86_64,
            "`r99` is not a register",
        );
        // what only the instruction table says is an error when strict, a warning otherwise: the
        // table has no assembler aliases (`mov x0, x1` is an `orr`)
        rejected_strict(
            "asm.block aarch64 { add x0, x1 }",
            CpuArch::AArch64,
            "takes",
        );
        rejected_strict(
            "asm.block x86_64 { mov rax, rbx, rcx }",
            CpuArch::X86_64,
            "takes 1 or 2",
        );
        rejected_strict(
            "asm.block aarch64 { addd x0, x0, x1 }",
            CpuArch::AArch64,
            "did you mean `add",
        );
        let (report, ok) = verify(
            "asm.block aarch64 { add x0, x1 }",
            CpuArch::AArch64,
            DialectVerifyPass::new(),
        );
        assert!(ok, "a warning, not an error:\n{report}");
        assert!(
            report.contains("warning") && report.contains("takes"),
            "{report}"
        );
        clean("asm.block aarch64 { mov x0, x1 }", CpuArch::AArch64);
        // implicit operands: written without any
        clean("asm.block x86_64 { rep movsb }", CpuArch::X86_64);
        // NEON: the arrangement is part of the blob's mnemonic
        clean(
            "asm.block aarch64 { cnt v0.8b, v0.8b\n addv b0, v0.8b }",
            CpuArch::AArch64,
        );
    }

    #[test]
    fn registers_must_be_the_right_class_in_a_plain_form() {
        // an immediate where the second register goes
        rejected_strict(
            "asm.block riscv64 { addi a0, 5, a1 }",
            CpuArch::RiscV64,
            "operand 2",
        );
        clean("asm.block riscv64 { addi a0, a1, 5 }", CpuArch::RiscV64);
    }

    #[test]
    fn bindings_and_virtual_registers() {
        rejected(
            "asm.block aarch64 ins(x0 = %a, x0 = %b) { nop }",
            CpuArch::AArch64,
            "bound twice",
        );
        rejected(
            "asm.block aarch64 ins(x77 = %a) { nop }",
            CpuArch::AArch64,
            "not a register",
        );
        rejected(
            "asm.block aarch64 { add $t, x0, x1 }",
            CpuArch::AArch64,
            "`$t` is not declared",
        );
        rejected(
            "asm.block aarch64 clobbers(banana) { nop }",
            CpuArch::AArch64,
            "cannot be clobbered",
        );
    }

    #[test]
    fn every_kind_of_finding_says_how_to_write_it() {
        // a register that does not exist: the nearest real one and how they look
        rejected(
            "asm.block aarch64 { add x0, x99, x1 }",
            CpuArch::AArch64,
            "registers of this architecture are written like",
        );
        // an operand count: the forms the table lists, as signatures
        rejected_strict(
            "asm.block aarch64 { add x0, x1 }",
            CpuArch::AArch64,
            "forms in the instruction table:",
        );
        rejected_strict(
            "asm.block aarch64 { add x0, x1 }",
            CpuArch::AArch64,
            "add <GPR",
        );
        // a virtual register used but never declared: the syntax that declares it
        rejected(
            "asm.block aarch64 { add $t, x0, x1 }",
            CpuArch::AArch64,
            "`ins(gp64 $a = %v)`",
        );
        // an unknown class: the classes there are
        rejected(
            "asm.block aarch64 ins(gp99 $a = %a) { nop }",
            CpuArch::AArch64,
            "the classes of this architecture: gp32, gp64",
        );
        // a block for another architecture: how to guard it
        rejected(
            "asm.block x86_64 { nop }",
            CpuArch::AArch64,
            "put the block in a `target.if`",
        );
        // clobbers: what is accepted
        rejected(
            "asm.block aarch64 clobbers(banana) { nop }",
            CpuArch::AArch64,
            "`clobbers exact(...)` replaces it",
        );
        // a mnemonic the table lacks: the forms of the nearest one
        let (report, _) = verify(
            "asm.block aarch64 { addd x0, x0, x1 }",
            CpuArch::AArch64,
            DialectVerifyPass::new(),
        );
        let flat = flatten(&report);
        assert!(
            flat.contains("did you mean add") && flat.contains("forms in the instruction table"),
            "{report}"
        );
    }

    #[test]
    fn a_label_defined_twice() {
        rejected(
            "asm.block aarch64 {\nstart:\n  nop\nstart:\n  nop\n}",
            CpuArch::AArch64,
            "defined twice",
        );
        rejected(
            "asm.block aarch64 {\nstart:\n  nop\nstart:\n  nop\n}",
            CpuArch::AArch64,
            "a numeric label",
        );
    }

    #[test]
    fn ptx_has_nothing_to_check_against() {
        clean(
            "asm.block ptx {\n  add.s32 %r1, %r2, %r3\n}",
            CpuArch::AArch64,
        );
    }

    #[test]
    fn the_reference_files_verify_clean_for_every_architecture() {
        for file in ["asm.dil", "asm_reference.dil"] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../examples/dil")
                .join(file);
            let src = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let mut c = run_with(&src, Arc::new(AsmDialect));
            assert!(!c.has_error, "{file}: {}", c.diagnostics);
            let capture = StringConsumer::new();
            let consumer: Arc<dyn Consumer> = capture.clone();
            let codes = dark_lang_diagnostics::code_registry();
            let mut manager = PassManager::new();
            manager
                .keep_going(true)
                .add(DialectVerifyPass::new().any_target());
            let _ = manager.run(&c.ctx, &mut c.module, &consumer, &codes);
            let report = capture.take();
            // what only the table says (`nop`, `mov x0, x1`, `rdcycle` are aliases it lacks) is a
            // warning; an error here is a false positive
            assert!(
                !report.contains("error"),
                "{file}: false positives:\n{report}"
            );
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
            (
                "wasm",
                CpuArch::Wasm32,
                "local.get 0\n i32.const 42\n i32.add",
            ),
            ("arm", CpuArch::AArch32, "mov r0, r1"),
            ("arm", CpuArch::AArch32Be, "mov r0, r1"),
        ] {
            clean(&format!("asm.block {arch} {{ {body} }}"), target);
        }
        rejected(
            "asm.block systemz { nop }",
            CpuArch::AArch64,
            "put the block in a `target.if`",
        );
        rejected(
            "asm.block arm { mov r0, r99 }",
            CpuArch::AArch32,
            "`r99` is not a register",
        );
    }
    #[test]
    fn device_architectures_are_checked_against_their_tables() {
        clean(
            "asm.block ptx ins(b64 $a = %a, b64 $b = %b) outs(b32 $r : i32) {\n  add.s32 $r, $a, $b\n}",
            CpuArch::X86_64,
        );
        // PTX registers are declared by the program: any `%name` is one
        clean(
            "asm.block ptx ins(%f1 = %a, %f2 = %b) outs(%f3 : i32) {\n  add.s32 %f3, %f1, %f2\n  mov.u32 %f3, %tid.x\n}",
            CpuArch::X86_64,
        );
        rejected(
            "asm.block ptx ins(f33 $a = %a) { membar.gl }",
            CpuArch::X86_64,
            "`f33` is not a register class",
        );
        rejected(
            "asm.block ptx ins($a = %a) { membar.gl }",
            CpuArch::X86_64,
            "needs a class",
        );
        rejected(
            "asm.block ptx { add.s32 $r, $a, $b }",
            CpuArch::X86_64,
            "`$r` is not declared",
        );
        rejected(
            "asm.block ptx ins(r1 = %a) { membar.gl }",
            CpuArch::X86_64,
            "`r1` is not a register",
        );
        rejected(
            "asm.block ptx ins(%r1 = %a, %r1 = %b) { membar.gl }",
            CpuArch::X86_64,
            "bound twice",
        );
        // the table's findings are warnings unless strict
        let (report, ok) = verify(
            "asm.block ptx { addd.s32 %r1, %r1, %r1 }",
            CpuArch::X86_64,
            DialectVerifyPass::new(),
        );
        assert!(
            ok && report.contains("is not in the instruction table of ptx")
                && report.contains("add.s32"),
            "{report}"
        );
        rejected_strict(
            "asm.block ptx { add.s32 %r1, %r2 }",
            CpuArch::X86_64,
            "takes",
        );

        clean("asm.block amdgcn { s_endpgm }", CpuArch::X86_64);
        clean(
            "asm.block amdgcn ins(v[0:1] = %a, s[2:3] = %b) outs(v1 : i32) { v_add_f32 v1, v0, vcc }",
            CpuArch::X86_64,
        );
        clean(
            "asm.block amdgcn ins(vgpr64 $a = %a) outs(vgpr32 $r : i32) { v_mov_b32 $r, $a }",
            CpuArch::X86_64,
        );
        rejected(
            "asm.block amdgcn ins(q0 = %a) { s_endpgm }",
            CpuArch::X86_64,
            "`q0` is not a register",
        );
        rejected(
            "asm.block amdgcn ins(v0 = %a, v0 = %b) { s_endpgm }",
            CpuArch::X86_64,
            "bound twice",
        );
        rejected(
            "asm.block amdgcn ins(gp64 $a = %a) { s_endpgm }",
            CpuArch::X86_64,
            "`gp64` is not a register class",
        );
        let (report, ok) = verify(
            "asm.block amdgcn { v_ad_f32 v0, v1, v2 }",
            CpuArch::X86_64,
            DialectVerifyPass::new(),
        );
        assert!(
            ok && report.contains("is not in the instruction table of amdgcn")
                && report.contains("did you mean"),
            "{report}"
        );
    }

    #[test]
    fn spirv_is_checked_against_the_khronos_grammar() {
        // result first, as the SPIR-V assembler writes it, and in the operand order of the grammar
        clean(
            "asm.block spirv ins(%x = %a, %y = %b) outs(%sum : i32) {\n  %int = OpTypeInt 32 1\n  %sum = OpIAdd %int %x %y\n}",
            CpuArch::X86_64,
        );
        clean(
            "asm.block spirv { OpTypeInt %int, 32, 1\n OpIAdd %int, %r, %int, %int }",
            CpuArch::X86_64,
        );
        clean(
            "asm.block spirv ins(%t = %a, %v = %b) { %p = OpTypePointer Function %t\n OpStore %p %v\n OpDecorate %v Location 0 }",
            CpuArch::X86_64,
        );
        rejected(
            "asm.block spirv { %r = OpIAdd %t %a }",
            CpuArch::X86_64,
            "takes at least 4",
        );
        rejected(
            "asm.block spirv { %r = OpIAdd %t %a 7 }",
            CpuArch::X86_64,
            "operand 4 of `OpIAdd` should be an id",
        );
        rejected(
            "asm.block spirv { %r = OpStore %p %v }",
            CpuArch::X86_64,
            "has no result",
        );
        rejected(
            "asm.block spirv { %p = OpTypePointer Fucntion %t }",
            CpuArch::X86_64,
            "did you mean `Function`",
        );
        rejected(
            "asm.block spirv { OpStore %p %v %w %x }",
            CpuArch::X86_64,
            "takes 2",
        );
        // an unknown opcode is a warning, as an extension may add one
        let (report, ok) = verify(
            "asm.block spirv { %r = OpIAd %t %a %b }",
            CpuArch::X86_64,
            DialectVerifyPass::new(),
        );
        assert!(
            ok && report.contains("is not a SPIR-V instruction"),
            "{report}"
        );
        // and it prints the way it was written
        let wrapped = "func.func @f(%a: i64, %b: i64, %c: i64) {\nasm.block spirv { %r = OpIAdd %t %a %b }\n func.return\n}";
        let c = run_with(wrapped, Arc::new(AsmDialect));
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .unwrap();
        assert!(text.contains("%r = OpIAdd %t %a %b"), "{text}");
    }

    /// LLVM's table says which features an instruction needs, and the target says which it has.
    #[test]
    fn an_instruction_must_exist_on_the_targets_core() {
        let spec = |text: &str| -> dark_lang_features::target::TargetSpec { text.parse().unwrap() };
        let on = |text: &str, src: &str| {
            flatten(&verify_spec(src, spec(text), DialectVerifyPass::new()).0)
        };

        // a SIMD instruction on a target that has no SIMD beyond the baseline
        let fma = "asm.block x86_64 { vfmadd231ps ymm0, ymm1, ymm2, ymm3 }";
        let report = on("x86_64-unknown-linux-gnu", fma);
        assert!(
            report.contains("vfmadd231ps needs fma, which this target does not have"),
            "{report}"
        );
        assert!(report.contains("does not have"), "{report}");
        // the help teaches: where the target stands, what would do, three ways out
        assert!(
            report.contains("target x86_64-unknown-linux-gnu · core generic"),
            "{report}"
        );
        assert!(
            report.contains("needs one of") && report.contains("← simplest"),
            "{report}"
        );
        assert!(report.contains("three ways out"), "{report}");
        assert!(
            report.contains("--target x86_64-unknown-linux-gnu:generic,+fma"),
            "{report}"
        );
        assert!(report.contains("target.if {feature = \"fma\"}"), "{report}");
        // the core, or a feature asked for, has it
        assert!(
            !on("x86_64-unknown-linux-gnu:haswell", fma).contains("needs"),
            "haswell has fma"
        );
        assert!(!on("x86_64-unknown-linux-gnu:generic,+fma", fma).contains("needs"));
        assert!(
            on("x86_64-unknown-linux-gnu:generic,+fma,-fma", fma).contains("needs"),
            "taken away again"
        );
        // an instruction every core has
        assert!(
            !on(
                "x86_64-unknown-linux-gnu",
                "asm.block x86_64 { add rax, rbx }"
            )
            .contains("needs")
        );

        // AArch64: LSE atomics and the dot product are features, not the baseline
        let atomics = "asm.block aarch64 { ldadd x0, x1, [x2] }";
        assert!(
            on("aarch64-unknown-linux-gnu", atomics)
                .contains("ldadd needs lse, which this target does not have")
        );
        assert!(
            !on("aarch64-apple-darwin:apple-m4", atomics).contains("needs"),
            "apple-m4 has lse"
        );
        assert!(
            !on(
                "aarch64-unknown-linux-gnu",
                "asm.block aarch64 { add x0, x1, x2 }"
            )
            .contains("needs")
        );

        // device code has a target of its own: nothing is judged against the module's
        assert!(!on("x86_64-unknown-linux-gnu", "asm.block amdgcn { s_endpgm }").contains("needs"));
        // and strictness makes it an error
        let strict = verify_spec(
            fma,
            spec("x86_64-unknown-linux-gnu"),
            DialectVerifyPass::new().strict(),
        );
        assert!(
            !strict.1 && flatten(&strict.0).contains("needs fma, which this target does not have")
        );
    }

    /// A block can name its own core, and device code needs one.
    #[test]
    fn a_block_can_name_the_core_it_runs_on() {
        let on = |text: &str, src: &str| -> String {
            flatten(&verify_spec(src, text.parse().unwrap(), DialectVerifyPass::new()).0)
        };
        let host = "x86_64-unknown-linux-gnu";
        // the module's core lacks fma; a block for a core that has it is fine
        let plain = "asm.block x86_64 { vfmadd231ps ymm0, ymm1, ymm2, ymm3 }";
        let named = "asm.block x86_64 attributes {cpu = \"haswell\"} { vfmadd231ps ymm0, ymm1, ymm2, ymm3 }";
        assert!(on(host, plain).contains("needs fma, which this target does not have"));
        assert!(!on(host, named).contains("needs"), "{}", on(host, named));
        let odd = "asm.block x86_64 attributes {cpu = \"haswel\"} { nop }";
        let report = on(host, odd);
        assert!(
            report.contains("haswel is not a core") && report.contains("did you mean haswell"),
            "{report}"
        );

        // device code is judged against the chip it names, and against nothing without one
        let mfma = |chip: &str| {
            format!(
                "asm.block amdgcn attributes {{cpu = \"{chip}\"}} {{ v_accvgpr_read_b32 v0, a0 }}"
            )
        };
        let bare = "asm.block amdgcn { v_accvgpr_read_b32 v0, a0 }";
        assert!(
            !on(host, bare).contains("needs"),
            "no chip named: nothing is known"
        );
        assert!(
            !on(host, &mfma("gfx942")).contains("needs"),
            "{}",
            on(host, &mfma("gfx942"))
        );
        assert!(
            on(host, &mfma("gfx1100")).contains("needs mai-insts, which this target does not have"),
            "{}",
            on(host, &mfma("gfx1100"))
        );
        assert!(on(host, &mfma("gfx9999")).contains("is not a core of LLVM's amdgcn table"));
    }

    #[test]
    fn spirv_ids_are_defined_before_they_are_used() {
        let on = |src: &str| flatten(&verify(src, CpuArch::X86_64, DialectVerifyPass::new()).0);
        // defined by an earlier instruction, or bound by `ins`
        assert!(!on("asm.block spirv ins(%x = %a) outs(%s : i32) {\n %int = OpTypeInt 32 1\n %s = OpIAdd %int %x %x\n}").contains("nothing defines"));
        // never defined anywhere
        let report = on("asm.block spirv { %int = OpTypeInt 32 1\n %s = OpIAdd %int %x %x }");
        assert!(
            report.contains("%x is used, but nothing defines it"),
            "{report}"
        );
        // defined, but further down: a warning for an instruction that needs it first
        let report = on("asm.block spirv { %s = OpIAdd %int %int %int\n %int = OpTypeInt 32 1 }");
        assert!(
            report.contains("%int is used before the instruction that defines it"),
            "{report}"
        );
        // names and annotations come before what they name
        let report = on(
            "asm.block spirv { OpDecorate %s RelaxedPrecision\n OpName %s, \"sum\"\n %int = OpTypeInt 32 1\n %s = OpIAdd %int %int %int }",
        );
        assert!(!report.contains("before the instruction"), "{report}");
        // a result the block declares must be made by it
        let report = on("asm.block spirv outs(%missing : i32) { %int = OpTypeInt 32 1 }");
        assert!(report.contains("%missing is declared as a result by outs(...), but no instruction in the block defines it"), "{report}");
    }

    #[test]
    fn class_widths_come_from_the_name() {
        assert_eq!(class_bits("GPR64"), Some(64));
        assert_eq!(class_bits("VReg_128"), Some(128));
        assert_eq!(class_bits("G8RC_NOX0"), Some(64));
        assert_eq!(class_bits("F4RC"), Some(32));
        assert_eq!(class_bits("GPRC"), None);
    }

    #[test]
    fn a_bound_value_must_fit_its_register() {
        // 64-bit values in 64-bit registers, narrower values in wider ones
        clean(
            "asm.block aarch64 ins(x0 = %a) outs(x0 : i64) { add x0, x0, x0 }",
            CpuArch::AArch64,
        );
        clean(
            "asm.block aarch64 ins(x0 = %a) outs(w0 : i32) { add w0, w0, w0 }",
            CpuArch::AArch64,
        );
        clean(
            "asm.block x86_64 ins(rax = %a) outs(eax : i32) { mov eax, eax }",
            CpuArch::X86_64,
        );
        // i64 in a 32-bit register, and a 32-bit result read from nothing wider than 16
        rejected(
            "asm.block aarch64 ins(w0 = %a) { nop }",
            CpuArch::AArch64,
            "`w0` holds 32 bits, but the value bound to it is `i64`, 64 bits",
        );
        rejected(
            "asm.block x86_64 outs(ax : i64) { nop }",
            CpuArch::X86_64,
            "`ax` holds 16 bits",
        );
        // a virtual register: the class is the width
        rejected(
            "asm.block aarch64 ins(gp32 $a = %a) { add $a, $a, $a }",
            CpuArch::AArch64,
            "holds 32 bits",
        );
        clean(
            "asm.block aarch64 ins(gp64 $a = %a) { add $a, $a, $a }",
            CpuArch::AArch64,
        );
    }

    #[test]
    fn an_immediate_must_fit_the_encoding() {
        clean(
            "asm.block riscv64 outs(a0 : i64) { addi a0, a0, 2047 }",
            CpuArch::RiscV64,
        );
        clean(
            "asm.block riscv64 outs(a0 : i64) { addi a0, a0, -2048 }",
            CpuArch::RiscV64,
        );
        rejected_strict(
            "asm.block riscv64 outs(a0 : i64) { addi a0, a0, 2048 }",
            CpuArch::RiscV64,
            "operand 3 of `addi` is `2048`, but it only holds `-2048` to `2047`",
        );
        rejected_strict(
            "asm.block riscv64 outs(a0 : i64) { lui a0, 1048576 }",
            CpuArch::RiscV64,
            "only holds `0` to `1048575`",
        );
        // a shift amount depends on the machine width; a displacement is an immediate of the form
        rejected_strict(
            "asm.block riscv64 outs(a0 : i64) { slli a0, a0, 64 }",
            CpuArch::RiscV64,
            "only holds `0` to `63`",
        );
        clean(
            "asm.block riscv64 outs(a0 : i64) { slli a0, a0, 63 }",
            CpuArch::RiscV64,
        );
        rejected_strict(
            "asm.block riscv64 ins(a1 = %a) outs(a0 : i64) { lw a0, 2048(a1) }",
            CpuArch::RiscV64,
            "only holds `-2048` to `2047`",
        );
        clean(
            "asm.block riscv64 ins(a1 = %a) outs(a0 : i64) { lw a0, -2048(a1) }",
            CpuArch::RiscV64,
        );
        rejected_strict(
            "asm.block aarch64 ins(x1 = %a) outs(x0 : i64) { add x0, x1, x1, lsl #64 }",
            CpuArch::AArch64,
            "only holds `0` to `63`",
        );
        rejected_strict(
            "asm.block aarch64 ins(w1 = %a) outs(w0 : i32) { add w0, w1, w1, lsl #32 }",
            CpuArch::AArch64,
            "only holds `0` to `31`",
        );
        clean(
            "asm.block aarch64 ins(x1 = %a) outs(x0 : i64) { add x0, x1, x1, lsl #3 }",
            CpuArch::AArch64,
        );
        // x86 immediates are not ranged: the assembler picks the encoding
        clean(
            "asm.block x86_64 outs(eax : i32) { mov eax, 100000 }",
            CpuArch::X86_64,
        );
    }
}
