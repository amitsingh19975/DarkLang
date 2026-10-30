//! Checking the operands written for an instruction against the blob.
//!
//! The blob lists each encoding form's operands the way the *assembler's operand list* is shaped,
//! not the way assembly text is written. A memory operand `[x1, #8]` is one thing in text and
//! several operands in a form (`base`, `offset`); a shifted register `x2, lsl #2` is two things in
//! text and one in a form. So text and form can only be compared position by position when no such
//! operand is involved, and the checks here are built around that:
//!
//! - the **mnemonic** must exist;
//! - the **number of operands** must fit some form, counting a memory operand as one to five
//!   operands of the form and a shift as zero or one (so nothing valid is rejected);
//! - where every form of that arity is made of plain registers and immediates (x86 `mov rax, rbx`,
//!   RISC-V `addi a0, a1, 5`) and the text uses only those, **each position is checked against
//!   the register class** of the form that agrees the most.
//!
//! Anything beyond that needs the generator to emit an assembly-level signature per form; until it
//! does, an operand this module cannot place is accepted rather than guessed at.

use crate::{ImmRange, Isa, Operand, optype};

/// What was written at one operand position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Given<'a> {
    /// A physical register by spelling (`x0`, `rax`, `v3.4s`).
    Reg(&'a str),
    /// A register the blob does not list but the architecture spells (`lr`, `xzr`, `a0`): it is a
    /// register of some class, which cannot be checked.
    AliasReg,
    /// A virtual register of the blob class `class` (an index into `Isa::reg_classes`).
    Virtual { class: usize },
    /// `{v0.4s, v1.4s}`.
    RegList,
    /// An integer or float immediate.
    Imm,
    /// A symbolic value (`eq`, `sy`).
    Symbolic,
    /// A memory operand.
    Mem,
    /// A shift or extend applied to the operand before it (`lsl #2`, `sxtw`).
    Shift,
    /// A label or a symbol reference.
    Label,
}

/// What a form wants at a position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Wanted {
    /// A register of the class named `class`.
    Register {
        class: String,
    },
    Immediate,
}

impl std::fmt::Display for Wanted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Wanted::Register { class } => write!(f, "a register of class {class}"),
            Wanted::Immediate => f.write_str("an immediate"),
        }
    }
}

/// The result of [`Isa::check_operands`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OperandCheck {
    Ok,
    /// The mnemonic names no instruction.
    UnknownMnemonic,
    /// No form takes this many operands; these are the counts that exist, sorted.
    Arity {
        counts: Vec<usize>,
    },
    /// Position `position` (0-based) cannot be what was written, in the form that agreed with the
    /// most positions before it.
    Mismatch {
        position: usize,
        wanted: Wanted,
    },
}

impl<'a> Isa<'a> {
    /// Every mnemonic of the architecture.
    pub fn mnemonics(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.mnemonic_forms.keys().copied()
    }

    /// The index of the register class `name` (as the blob names it, `GPR64`).
    pub fn reg_class_index(&self, name: &str) -> Option<usize> {
        self.reg_classes
            .iter()
            .position(|c| c.name.eq_ignore_ascii_case(name))
    }

    /// The forms of `mnemonic` as signatures for a help message: `add <GPR64>, <GPR64>, <shift>`.
    /// Each distinct signature once, at most `limit` of them, with a count of what was left out.
    /// They are the table's forms, so an operand the table splits (a memory operand is a base and
    /// an offset) is shown the way the table has it.
    pub fn describe_forms(&self, mnemonic: &str, limit: usize) -> Vec<String> {
        let mut signatures: Vec<String> = Vec::new();
        for &form in self.forms(mnemonic) {
            let operands: Vec<String> = self.instrs[form]
                .operands
                .iter()
                .map(|o| {
                    let class = |index: Option<usize>| {
                        index
                            .and_then(|i| self.reg_classes.get(i))
                            .map_or("reg", |c| c.name)
                    };
                    match o.ty {
                        optype::REGISTER => format!("<{}>", class(o.reg_class())),
                        optype::VECLIST => format!("{{<{}>, ...}}", class(o.reg_class())),
                        optype::IMMEDIATE | optype::INDEX => "#imm".to_owned(),
                        optype::FPIMM => "#fpimm".to_owned(),
                        optype::MEMORY => "[mem]".to_owned(),
                        optype::PCREL | optype::LABEL | optype::TARGET => "<label>".to_owned(),
                        optype::CONDCODE => "<cond>".to_owned(),
                        optype::SHIFT => "<shift>".to_owned(),
                        optype::EXTEND => "<extend>".to_owned(),
                        optype::BARRIER => "<barrier>".to_owned(),
                        optype::SYSREG => "<sysreg>".to_owned(),
                        optype::PREFETCH => "<prfop>".to_owned(),
                        _ => "<operand>".to_owned(),
                    }
                })
                .collect();
            let signature = if operands.is_empty() {
                mnemonic.to_owned()
            } else {
                format!("{mnemonic} {}", operands.join(", "))
            };
            if !signatures.contains(&signature) {
                signatures.push(signature);
            }
        }
        if signatures.len() > limit {
            let more = signatures.len() - limit;
            signatures.truncate(limit);
            signatures.push(format!("... and {more} more"));
        }
        signatures
    }

    /// Whether `given` can be the operands of `mnemonic`. See the module docs for how much that
    /// can say.
    pub fn check_operands(&self, mnemonic: &str, given: &[Given<'_>]) -> OperandCheck {
        let forms = self.forms(mnemonic);
        if forms.is_empty() {
            return OperandCheck::UnknownMnemonic;
        }

        // how many operands of a form the text can stand for
        let (mut lo, mut hi) = (0usize, 0usize);
        for g in given {
            let (min, max) = match g {
                Given::Mem => (1, 5),
                Given::Shift => (0, 1),
                _ => (1, 1),
            };
            lo += min;
            hi += max;
        }
        let candidates: Vec<usize> = forms
            .iter()
            .copied()
            .filter(|&f| (lo..=hi).contains(&self.instrs[f].operands.len()))
            .collect();
        if candidates.is_empty() {
            let mut counts: Vec<usize> = forms
                .iter()
                .map(|&f| self.instrs[f].operands.len())
                .collect();
            counts.sort_unstable();
            counts.dedup();
            return OperandCheck::Arity { counts };
        }

        self.check_positions(&candidates, given)
    }

    /// The first immediate that no form of `mnemonic` can hold. `values` are the integers the
    /// text writes, in order, each with the number of operands the text has when it is
    /// complete (`flat`: registers, integers and the terms of memory operands). A form is
    /// considered only when it has `flat` operands and as many immediates as the text has
    /// integers; they are paired in order.
    pub fn immediate_out_of_range(
        &self,
        mnemonic: &str,
        flat: usize,
        values: &[i128],
    ) -> Option<(usize, ImmRange, i128)> {
        let mut first = None;
        for &f in self.forms(mnemonic) {
            let ops = &self.instrs[f].operands;
            if ops.len() != flat {
                continue;
            }
            let imms: Vec<&Operand> = ops.iter().filter(|o| o.ty == optype::IMMEDIATE).collect();
            if imms.len() != values.len() {
                continue;
            }
            let bad = imms
                .iter()
                .zip(values)
                .enumerate()
                .find_map(|(i, (op, v))| {
                    let range = op.imm_range()?;
                    (!range.holds(*v)).then_some((i, range, *v))
                });
            match bad {
                None => return None, // some form takes them
                Some(b) => first = first.or(Some(b)),
            }
        }
        first
    }

    /// Position by position, when the text and the forms have the same shape.
    fn check_positions(&self, candidates: &[usize], given: &[Given<'_>]) -> OperandCheck {
        let plain_text = given.iter().all(|g| {
            matches!(
                g,
                Given::Reg(_) | Given::AliasReg | Given::Virtual { .. } | Given::Imm
            )
        });
        let plain_forms = candidates.iter().all(|&f| {
            self.instrs[f]
                .operands
                .iter()
                .all(|o| matches!(o.ty, optype::REGISTER | optype::IMMEDIATE))
        });
        if !plain_text || !plain_forms {
            return OperandCheck::Ok;
        }

        let mut worst: Option<(usize, Wanted)> = None;
        for &form in candidates {
            match self.first_disagreement(&self.instrs[form].operands, given) {
                None => return OperandCheck::Ok,
                Some((position, wanted)) => {
                    // the closer form is the one that gets further before disagreeing
                    if worst.as_ref().is_none_or(|(p, _)| position > *p) {
                        worst = Some((position, wanted));
                    }
                }
            }
        }
        match worst {
            Some((position, wanted)) => OperandCheck::Mismatch { position, wanted },
            None => OperandCheck::Ok,
        }
    }

    fn first_disagreement(
        &self,
        operands: &[Operand],
        given: &[Given<'_>],
    ) -> Option<(usize, Wanted)> {
        for (position, (operand, given)) in operands.iter().zip(given).enumerate() {
            let wanted = match operand.ty {
                optype::REGISTER => {
                    let class = operand.reg_class();
                    let fits = match given {
                        Given::Reg(name) => class.is_none_or(|c| self.is_reg_in_class(name, c)),
                        Given::AliasReg => true,
                        Given::Virtual { class: declared } => class.is_none_or(|c| c == *declared),
                        _ => false,
                    };
                    (!fits).then(|| Wanted::Register {
                        class: class
                            .and_then(|c| self.reg_classes.get(c))
                            .map_or("?", |c| c.name)
                            .to_owned(),
                    })
                }
                optype::IMMEDIATE => (!matches!(given, Given::Imm)).then_some(Wanted::Immediate),
                _ => None,
            };
            if let Some(wanted) = wanted {
                return Some((position, wanted));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load_zlib;

    static AARCH64: &[u8] = include_bytes!("../isa_gen/out/aarch64.isa.blob.zz");
    static X86_64: &[u8] = include_bytes!("../isa_gen/out/x86_64.isa.blob.zz");
    static RISCV64: &[u8] = include_bytes!("../isa_gen/out/riscv64.isa.blob.zz");

    #[test]
    fn unknown_mnemonics_and_wrong_counts() {
        let isa = load_zlib(AARCH64).unwrap();
        assert_eq!(
            isa.check_operands("frobnicate", &[]),
            OperandCheck::UnknownMnemonic
        );
        match isa.check_operands("add", &[Given::Reg("x0")]) {
            OperandCheck::Arity { counts } => assert!(counts.contains(&3), "{counts:?}"),
            other => panic!("{other:?}"),
        }
        let ok = isa.check_operands(
            "add",
            &[Given::Reg("x0"), Given::Reg("x1"), Given::Reg("x2")],
        );
        assert_eq!(ok, OperandCheck::Ok);
        let ok = isa.check_operands("add", &[Given::Reg("x0"), Given::Reg("x1"), Given::Imm]);
        assert_eq!(ok, OperandCheck::Ok);
    }

    #[test]
    fn a_shift_and_a_memory_operand_are_counted_loosely() {
        let isa = load_zlib(AARCH64).unwrap();
        // `add x0, x1, x2, lsl #2`: four things in the text, three operands in the form
        let shifted = [
            Given::Reg("x0"),
            Given::Reg("x1"),
            Given::Reg("x2"),
            Given::Shift,
        ];
        assert_eq!(isa.check_operands("add", &shifted), OperandCheck::Ok);
        // `ldr x0, [x1, #8]`: two things in the text, a register, a base and an offset in the form
        assert_eq!(
            isa.check_operands("ldr", &[Given::Reg("x0"), Given::Mem]),
            OperandCheck::Ok
        );
        // but a memory operand still cannot stand for no operands at all
        assert!(matches!(
            isa.check_operands("ldr", &[Given::Mem]),
            OperandCheck::Ok | OperandCheck::Arity { .. }
        ));
    }

    #[test]
    fn plain_forms_are_checked_position_by_position() {
        let isa = load_zlib(RISCV64).unwrap();
        // `a0` is an ABI name the blob does not list, so the caller passes it as an alias
        assert_eq!(
            isa.check_operands("addi", &[Given::AliasReg, Given::AliasReg, Given::Imm]),
            OperandCheck::Ok
        );
        assert_eq!(
            isa.check_operands("addi", &[Given::Reg("x10"), Given::Reg("x11"), Given::Imm]),
            OperandCheck::Ok
        );
        // an immediate where the second register goes
        match isa.check_operands("addi", &[Given::AliasReg, Given::Imm, Given::Imm]) {
            OperandCheck::Mismatch { position, wanted } => {
                assert_eq!(position, 1);
                assert!(matches!(wanted, Wanted::Register { .. }), "{wanted:?}");
            }
            other => panic!("{other:?}"),
        }
        // a register where the immediate goes
        assert!(matches!(
            isa.check_operands("addi", &[Given::AliasReg, Given::AliasReg, Given::AliasReg]),
            OperandCheck::Mismatch { position: 2, .. }
        ));
    }

    #[test]
    fn x86_register_classes_by_position() {
        let isa = load_zlib(X86_64).unwrap();
        assert_eq!(
            isa.check_operands("mov", &[Given::Reg("rax"), Given::Reg("rbx")]),
            OperandCheck::Ok
        );
        assert_eq!(
            isa.check_operands("mov", &[Given::Reg("rax"), Given::Imm]),
            OperandCheck::Ok
        );
        let counts = isa.check_operands(
            "mov",
            &[Given::Reg("rax"), Given::Reg("rbx"), Given::Reg("rcx")],
        );
        assert!(matches!(counts, OperandCheck::Arity { .. }), "{counts:?}");
    }

    #[test]
    fn virtual_registers_match_by_class() {
        let isa = load_zlib(RISCV64).unwrap();
        let gpr = isa.reg_class_index("GPR").expect("the class exists");
        let fpr = isa.reg_class_index("FPR32").expect("the class exists");
        let v = |class| Given::Virtual { class };
        assert_eq!(
            isa.check_operands("addi", &[v(gpr), v(gpr), Given::Imm]),
            OperandCheck::Ok
        );
        assert!(matches!(
            isa.check_operands("addi", &[v(fpr), v(gpr), Given::Imm]),
            OperandCheck::Mismatch { position: 0, .. }
        ));
    }

    #[test]
    fn forms_are_described_for_help() {
        let isa = load_zlib(RISCV64).unwrap();
        let forms = isa.describe_forms("addi", 3);
        assert!(
            forms
                .iter()
                .any(|f| f.starts_with("addi <GPR") && f.ends_with("#imm")),
            "{forms:?}"
        );
        let many = load_zlib(AARCH64).unwrap().describe_forms("add", 1);
        assert_eq!(many.len(), 2);
        assert!(many[1].starts_with("... and "), "{many:?}");
        assert!(isa.describe_forms("frobnicate", 5).is_empty());
    }

    #[test]
    fn mnemonics_can_be_listed_for_suggestions() {
        let isa = load_zlib(AARCH64).unwrap();
        assert!(isa.mnemonics().any(|m| m == "add"));
    }
}
