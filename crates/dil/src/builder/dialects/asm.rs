//! `asm`: inline assembly with an explicit register interface.

use std::panic::Location;

use rug::Integer;
use smallvec::SmallVec;

use super::super::{Attr, Builder, OpBuilder, Ty, Value, Values};
use crate::parser::ir::{
    dialect::ids::DialectPayload,
    loc::TokenSpanIndex,
    op::RegionKind,
    operands::{AsmMem, AsmMemTerm, AsmOperand},
};
use dark_lang_common::value_store::Radix;

const NO_SPAN: TokenSpanIndex = TokenSpanIndex::INVALID;

/// An operand of an assembly instruction. SSA values do not appear here; they enter the block
/// through [`AsmBlock::input`].
#[derive(Debug, Clone, PartialEq)]
pub enum AsmArg {
    /// `x0`, `rax`, `$a`
    Reg(String),
    /// `{v0.4s, v1.4s}`
    RegList(Vec<String>),
    /// An immediate; `hash` writes it `#8`.
    Imm {
        value: i128,
        hash: bool,
    },
    /// A float immediate.
    Real {
        value: f64,
        hash: bool,
    },
    /// `"text"`, for directives.
    Str(String),
    /// `lsl #2`, `sxtw`
    Shift {
        kind: String,
        amount: Option<i128>,
        hash: bool,
    },
    /// `eq`, `ish`, `sy`
    Sym(String),
    /// A label: `done`, `.Lloop`, `1b`.
    Label(String),
    /// A symbol path: `@a::@b`.
    SymbolRef(Vec<String>),
    Mem(AsmMemory),
}

/// `reg("x0")`
pub fn reg(name: impl Into<String>) -> AsmArg {
    AsmArg::Reg(name.into())
}

/// `8`
pub fn imm(value: i128) -> AsmArg {
    AsmArg::Imm { value, hash: false }
}

/// `#8`
pub fn hash_imm(value: i128) -> AsmArg {
    AsmArg::Imm { value, hash: true }
}

/// A label operand.
pub fn label(name: impl Into<String>) -> AsmArg {
    AsmArg::Label(name.into())
}

/// A memory operand: `[x1, #8]!`, `[rbx + rcx*4 + 8] : i64`, `8(a1)`. Terms are in source order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AsmMemory {
    terms: Vec<MemTerm>,
    writeback: bool,
    disp_form: bool,
    ty: Option<Ty>,
}

#[derive(Debug, Clone, PartialEq)]
enum MemTerm {
    Reg {
        name: String,
        neg: bool,
        comma: bool,
    },
    Imm {
        value: i128,
        hash: bool,
        comma: bool,
    },
    Scaled {
        reg: String,
        scale: i128,
        comma: bool,
    },
    Shift {
        kind: String,
        amount: Option<i128>,
        hash: bool,
    },
    Symbol {
        name: String,
        comma: bool,
    },
}

impl AsmMemory {
    pub fn new() -> Self {
        Self::default()
    }

    /// The first register of the address, or one added with a sign (`+ rcx`).
    pub fn reg(mut self, name: impl Into<String>) -> Self {
        let comma = false;
        self.terms.push(MemTerm::Reg {
            name: name.into(),
            neg: false,
            comma,
        });
        self
    }

    /// A register after a comma: `[x1, x2]`.
    pub fn comma_reg(mut self, name: impl Into<String>) -> Self {
        self.terms.push(MemTerm::Reg {
            name: name.into(),
            neg: false,
            comma: true,
        });
        self
    }

    /// A displacement written with a sign: `+ 8`.
    pub fn disp(mut self, value: i128) -> Self {
        self.terms.push(MemTerm::Imm {
            value,
            hash: false,
            comma: false,
        });
        self
    }

    /// A displacement after a comma, `#8`: `[x1, #8]`.
    pub fn comma_imm(mut self, value: i128) -> Self {
        self.terms.push(MemTerm::Imm {
            value,
            hash: true,
            comma: true,
        });
        self
    }

    /// `rcx*4`
    pub fn scaled(mut self, reg: impl Into<String>, scale: i128) -> Self {
        self.terms.push(MemTerm::Scaled {
            reg: reg.into(),
            scale,
            comma: false,
        });
        self
    }

    /// `, lsl 3`
    pub fn shift(mut self, kind: impl Into<String>, amount: Option<i128>) -> Self {
        self.terms.push(MemTerm::Shift {
            kind: kind.into(),
            amount,
            hash: false,
        });
        self
    }

    /// A symbol as displacement: `[rip + counter]`.
    pub fn symbol(mut self, name: impl Into<String>) -> Self {
        self.terms.push(MemTerm::Symbol {
            name: name.into(),
            comma: false,
        });
        self
    }

    /// `!` after the bracket.
    pub fn writeback(mut self) -> Self {
        self.writeback = true;
        self
    }

    /// Written `8(a1)` instead of in brackets.
    pub fn displacement_form(mut self) -> Self {
        self.disp_form = true;
        self
    }

    /// The access size, `: i64`.
    pub fn of_type(mut self, ty: Ty) -> Self {
        self.ty = Some(ty);
        self
    }
}

impl From<AsmMemory> for AsmArg {
    fn from(m: AsmMemory) -> AsmArg {
        AsmArg::Mem(m)
    }
}

impl From<&str> for AsmArg {
    /// A register.
    fn from(name: &str) -> AsmArg {
        AsmArg::Reg(name.to_owned())
    }
}

/// One instruction: `lock add x0, x0, x1`.
#[derive(Debug, Clone, Default)]
pub struct AsmInst {
    mnemonic: String,
    prefixes: Vec<String>,
    predicate: Option<String>,
    operands: Vec<AsmArg>,
    decorators: Vec<(usize, String)>,
}

impl AsmInst {
    pub fn new(mnemonic: impl Into<String>) -> Self {
        AsmInst {
            mnemonic: mnemonic.into(),
            ..Self::default()
        }
    }

    pub fn operand(mut self, arg: impl Into<AsmArg>) -> Self {
        self.operands.push(arg.into());
        self
    }

    pub fn operands<A: Into<AsmArg>>(mut self, args: impl IntoIterator<Item = A>) -> Self {
        self.operands.extend(args.into_iter().map(Into::into));
        self
    }

    /// `lock`, `rep`, …
    pub fn prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefixes.push(prefix.into());
        self
    }

    /// A condition in front of the mnemonic (ARM: `eq`).
    pub fn predicate(mut self, predicate: impl Into<String>) -> Self {
        self.predicate = Some(predicate.into());
        self
    }

    /// Text after operand `operand`: `{z}`.
    pub fn decorate(mut self, operand: usize, text: impl Into<String>) -> Self {
        self.decorators.push((operand, text.into()));
        self
    }
}

#[derive(Debug, Clone)]
struct Binding {
    class: Option<String>,
    reg: String,
}

/// An `asm.block`: the registers it reads and writes, and how it may behave. Built with chained
/// calls and given to [`AsmOps::asm_block`] with a closure for the body.
#[derive(Debug, Clone)]
pub struct AsmBlock {
    arch: String,
    inputs: Vec<(Binding, Value)>,
    outputs: Vec<(Binding, Ty)>,
    clobbers: Vec<String>,
    exact: bool,
    volatile: bool,
    pure: bool,
    readonly: bool,
}

impl AsmBlock {
    pub fn new(arch: impl Into<String>) -> Self {
        AsmBlock {
            arch: arch.into(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            clobbers: Vec::new(),
            exact: false,
            volatile: false,
            pure: false,
            readonly: false,
        }
    }

    /// `ins(x0 = %v)`: register `reg` holds `value` on entry.
    pub fn input(mut self, reg: impl Into<String>, value: Value) -> Self {
        self.inputs.push((
            Binding {
                class: None,
                reg: reg.into(),
            },
            value,
        ));
        self
    }

    /// `ins(gp64 $a = %v)`: a virtual register of class `class`, left to the allocator.
    pub fn virtual_input(
        mut self,
        class: impl Into<String>,
        reg: impl Into<String>,
        value: Value,
    ) -> Self {
        self.inputs.push((
            Binding {
                class: Some(class.into()),
                reg: reg.into(),
            },
            value,
        ));
        self
    }

    /// `outs(x0 : i64)`: a result that is read from `reg` on exit.
    pub fn output(mut self, reg: impl Into<String>, ty: Ty) -> Self {
        self.outputs.push((
            Binding {
                class: None,
                reg: reg.into(),
            },
            ty,
        ));
        self
    }

    /// `outs(gp64 $r : i64)`
    pub fn virtual_output(
        mut self,
        class: impl Into<String>,
        reg: impl Into<String>,
        ty: Ty,
    ) -> Self {
        self.outputs.push((
            Binding {
                class: Some(class.into()),
                reg: reg.into(),
            },
            ty,
        ));
        self
    }

    /// `clobbers(x9, memory)`, added to what the body is found to write.
    pub fn clobbers<S: Into<String>>(mut self, regs: impl IntoIterator<Item = S>) -> Self {
        self.clobbers.extend(regs.into_iter().map(Into::into));
        self
    }

    /// `clobbers exact(…)`: these and no others.
    pub fn exact_clobbers<S: Into<String>>(mut self, regs: impl IntoIterator<Item = S>) -> Self {
        self.exact = true;
        self.clobbers(regs)
    }

    pub fn volatile(mut self) -> Self {
        self.volatile = true;
        self
    }

    pub fn pure(mut self) -> Self {
        self.pure = true;
        self
    }

    pub fn readonly(mut self) -> Self {
        self.readonly = true;
        self
    }
}

/// The body of an `asm.block`, instruction by instruction.
pub struct AsmBody<'b> {
    b: &'b mut Builder,
}

impl AsmBody<'_> {
    /// `mnemonic operands…`
    #[track_caller]
    pub fn inst<A: Into<AsmArg>>(
        &mut self,
        mnemonic: &str,
        operands: impl IntoIterator<Item = A>,
    ) -> &mut Self {
        self.emit(AsmInst::new(mnemonic).operands(operands))
    }

    /// An instruction with prefixes, a predicate or decorators.
    #[track_caller]
    pub fn emit(&mut self, inst: AsmInst) -> &mut Self {
        let at = Location::caller();
        let AsmInst {
            mnemonic,
            prefixes,
            predicate,
            operands,
            decorators,
        } = inst;
        let operands = self.b.asm_operands(&operands, at);
        let payload = self.b.asm_payload(operands);
        let mut op = OpBuilder::start(self.b, "asm.inst", at)
            .attr("mnemonic", Attr::Str(mnemonic))
            .payload(payload);
        if !prefixes.is_empty() {
            op = op.attr(
                "prefixes",
                Attr::List(prefixes.into_iter().map(Attr::Str).collect()),
            );
        }
        if let Some(p) = predicate {
            op = op.attr("predicate", Attr::Str(p));
        }
        if !decorators.is_empty() {
            let entries = decorators.into_iter().map(|(i, text)| {
                Attr::dict([("operand", Attr::int(i)), ("text", Attr::Str(text))])
            });
            op = op.attr("decorators", Attr::List(entries.collect()));
        }
        op.build();
        self
    }

    /// `name:`
    #[track_caller]
    pub fn label(&mut self, name: &str) -> &mut Self {
        let at = Location::caller();
        OpBuilder::start(self.b, "asm.label", at)
            .attr("name", Attr::str(name))
            .build();
        self
    }

    /// `.name operands…`, separated by spaces.
    #[track_caller]
    pub fn directive<A: Into<AsmArg>>(
        &mut self,
        name: &str,
        operands: impl IntoIterator<Item = A>,
    ) -> &mut Self {
        self.directive_with(name, false, operands)
    }

    /// `.name a, b, c`
    #[track_caller]
    pub fn directive_commas<A: Into<AsmArg>>(
        &mut self,
        name: &str,
        operands: impl IntoIterator<Item = A>,
    ) -> &mut Self {
        self.directive_with(name, true, operands)
    }

    #[track_caller]
    fn directive_with<A: Into<AsmArg>>(
        &mut self,
        name: &str,
        comma: bool,
        operands: impl IntoIterator<Item = A>,
    ) -> &mut Self {
        let at = Location::caller();
        let args: Vec<AsmArg> = operands.into_iter().map(Into::into).collect();
        let operands = self.b.asm_operands(&args, at);
        let payload = self.b.asm_payload(operands);
        let mut op = OpBuilder::start(self.b, "asm.directive", at)
            .attr("name", Attr::str(name))
            .payload(payload);
        if comma {
            op = op.attr("comma", Attr::Unit);
        }
        op.build();
        self
    }

    /// `.inst 0xd503201f`: already encoded words.
    #[track_caller]
    pub fn raw(&mut self, words: &[i128]) -> &mut Self {
        let at = Location::caller();
        OpBuilder::start(self.b, "asm.raw", at)
            .attr(
                "words",
                Attr::List(words.iter().map(|&w| Attr::int(w)).collect()),
            )
            .build();
        self
    }

    /// The builder, to make types while writing the body.
    pub fn builder(&mut self) -> &mut Builder {
        self.b
    }
}

/// The `asm` dialect.
///
/// ```
/// # use dark_lang_dil::builder::prelude::*;
/// # use dark_lang_dil::builder::asm::*;
/// let mut b = Builder::new();
/// let i64 = b.i64();
/// b.func("add").arg("a", i64).arg("b", i64).returns(&[i64]).define(|b, a| {
///     let block = AsmBlock::new("aarch64")
///         .input("x0", a[0])
///         .input("x1", a[1])
///         .output("x0", i64)
///         .clobbers(["nzcv"])
///         .volatile();
///     let sum = b.asm_block(block, |asm| {
///         asm.inst("adds", ["x0", "x0", "x1"]);
///     });
///     sum[0]
/// });
/// ```
pub trait AsmOps {
    /// `asm.block arch ins(…) outs(…) … { body }`: returns the outputs, in order. The names of
    /// registers and instructions are not checked here (a later pass knows the architecture).
    fn asm_block(&mut self, block: AsmBlock, body: impl FnOnce(&mut AsmBody)) -> Values;
}

impl Builder {
    fn asm_ident(&self, s: &str) -> dark_lang_common::value_store::IdentifierId {
        self.module.intern_ident(s)
    }

    fn asm_int(&self, v: i128) -> dark_lang_common::value_store::IntId {
        self.module.buf.value_store.intern_int(Integer::from(v))
    }

    fn asm_payload(&mut self, operands: Vec<AsmOperand>) -> DialectPayload {
        let id = self.module.add_asm_operands(operands);
        DialectPayload::from_u32s(dark_lang_common::index::Index::value(&id) as u32, 0)
    }

    fn asm_operands(&mut self, args: &[AsmArg], at: &'static Location<'static>) -> Vec<AsmOperand> {
        args.iter()
            .filter_map(|a| self.asm_operand(a, at))
            .collect()
    }

    fn asm_operand(&mut self, arg: &AsmArg, at: &'static Location<'static>) -> Option<AsmOperand> {
        Some(match arg {
            AsmArg::Reg(r) => AsmOperand::Reg(self.asm_ident(r), NO_SPAN),
            AsmArg::RegList(rs) => {
                AsmOperand::RegList(rs.iter().map(|r| (self.asm_ident(r), NO_SPAN)).collect())
            }
            AsmArg::Imm { value, hash } => AsmOperand::Imm {
                id: self.asm_int(value.unsigned_abs() as i128),
                ty: crate::parser::ir::ids::TypeId::INVALID,
                radix: Radix::Decimal,
                neg: *value < 0,
                hash: *hash,
                span: NO_SPAN,
            },
            AsmArg::Real { value, hash } => match super::super::attr::real_from_f64(value.abs()) {
                Some(real) => AsmOperand::Real {
                    id: self.module.buf.value_store.intern_real(real),
                    ty: crate::parser::ir::ids::TypeId::INVALID,
                    neg: *value < 0.0,
                    hash: *hash,
                    span: NO_SPAN,
                },
                None => {
                    self.fail(
                        Some("asm.inst"),
                        format!("{value} is not a finite number"),
                        at,
                    );
                    return None;
                }
            },
            AsmArg::Str(s) => AsmOperand::Str(self.module.intern_string(s), NO_SPAN),
            AsmArg::Shift { kind, amount, hash } => AsmOperand::Shift {
                kind: self.asm_ident(kind),
                amount: amount.map(|a| self.asm_int(a)),
                hash: *hash,
                span: NO_SPAN,
            },
            AsmArg::Sym(s) => AsmOperand::SymbolicImm(self.asm_ident(s)),
            AsmArg::Label(l) => AsmOperand::Label(self.asm_ident(l), NO_SPAN),
            AsmArg::SymbolRef(path) => AsmOperand::SymbolRef(
                path.iter()
                    .map(|p| (self.asm_ident(p), NO_SPAN))
                    .collect::<SmallVec<_>>(),
            ),
            AsmArg::Mem(m) => {
                let terms = m
                    .terms
                    .iter()
                    .map(|t| match t {
                        MemTerm::Reg { name, neg, comma } => AsmMemTerm::Reg {
                            name: self.asm_ident(name),
                            neg: *neg,
                            comma: *comma,
                            span: NO_SPAN,
                        },
                        MemTerm::Imm { value, hash, comma } => AsmMemTerm::Imm {
                            value: self.asm_int(value.unsigned_abs() as i128),
                            neg: *value < 0,
                            hash: *hash,
                            comma: *comma,
                            span: NO_SPAN,
                        },
                        MemTerm::Scaled { reg, scale, comma } => AsmMemTerm::Scaled {
                            reg: self.asm_ident(reg),
                            scale: self.asm_int(*scale),
                            comma: *comma,
                            span: NO_SPAN,
                        },
                        MemTerm::Shift { kind, amount, hash } => AsmMemTerm::Shift {
                            kind: self.asm_ident(kind),
                            amount: amount.map(|a| self.asm_int(a)),
                            hash: *hash,
                            span: NO_SPAN,
                        },
                        MemTerm::Symbol { name, comma } => AsmMemTerm::Symbol {
                            name: self.asm_ident(name),
                            comma: *comma,
                            span: NO_SPAN,
                        },
                    })
                    .collect();
                AsmOperand::Mem(Box::new(AsmMem {
                    ty: m
                        .ty
                        .map_or(crate::parser::ir::ids::TypeId::INVALID, |t| t.0),
                    terms,
                    writeback: m.writeback,
                    disp_form: m.disp_form,
                    span: NO_SPAN,
                }))
            }
        })
    }
}

fn binding_attr(b: &Binding) -> Attr {
    let mut fields = vec![("reg", Attr::str(&b.reg))];
    if let Some(class) = &b.class {
        fields.push(("class", Attr::str(class)));
    }
    Attr::dict(fields)
}

impl AsmOps for Builder {
    #[track_caller]
    fn asm_block(&mut self, block: AsmBlock, body: impl FnOnce(&mut AsmBody)) -> Values {
        let at = Location::caller();
        let out_types: Vec<Ty> = block.outputs.iter().map(|(_, t)| *t).collect();
        let poison = || out_types.iter().map(|_| Value::POISON).collect::<Values>();
        if block.inputs.iter().any(|(_, v)| v.is_poison()) {
            return poison();
        }
        let mut op = OpBuilder::start(self, "asm.block", at)
            .attr("arch", Attr::str(&block.arch))
            .operands(&block.inputs.iter().map(|(_, v)| *v).collect::<Vec<_>>())
            .results(&out_types);
        if !block.inputs.is_empty() {
            op = op.attr(
                "inputs",
                Attr::List(block.inputs.iter().map(|(b, _)| binding_attr(b)).collect()),
            );
        }
        if !block.outputs.is_empty() {
            op = op.attr(
                "outputs",
                Attr::List(block.outputs.iter().map(|(b, _)| binding_attr(b)).collect()),
            );
        }
        if !block.clobbers.is_empty() || block.exact {
            op = op.attr(
                "clobbers",
                Attr::List(block.clobbers.iter().map(Attr::str).collect()),
            );
            if block.exact {
                op = op.attr("exact_clobbers", Attr::Unit);
            }
        }
        for (set, key) in [
            (block.volatile, "volatile"),
            (block.pure, "pure"),
            (block.readonly, "readonly"),
        ] {
            if set {
                op = op.attr(key, Attr::Unit);
            }
        }
        op.with_region(RegionKind::Asm, &[], |b, _| {
            let mut asm = AsmBody { b };
            body(&mut asm);
        });
        let id = op.op_id();
        let results = op.build();
        if self.module.ops.contains(id) {
            crate::parser::passes::asm_to_llvm::stamp_asm_block_flags(
                &self.ctx,
                &mut self.module,
                id,
            );
        }
        results
    }
}
