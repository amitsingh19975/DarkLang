//! IR for `asm.block`.
//!
//! ```text
//! %r = asm.block aarch64 ins(x0 = %a) outs(x0 : i64) volatile { adds x0, x0, x1 }
//! ```
//!
//! becomes an `asm.block` op with the inputs as operands, the outputs as results and a region of
//! kind `Asm` with one block. Everything about the interface that is not an SSA value is an
//! attribute: `arch`, `inputs` / `outputs` (the registers, with their class when virtual),
//! `clobbers`, `exact_clobbers`, `volatile`, `pure`, `readonly`.
//!
//! The body is a list of ops of this dialect, none of which has SSA operands or results:
//!
//! | op              | attributes                                             | payload        |
//! |-----------------|--------------------------------------------------------|----------------|
//! | `asm.inst`      | `mnemonic`, `prefixes`, `predicate`, `decorators`      | operand list   |
//! | `asm.label`     | `name`                                                 | none           |
//! | `asm.directive` | `name`, `comma` (operands were comma separated)        | operand list   |
//! | `asm.raw`       | `words` (the integers of `.inst`)                      | none           |
//!
//! Operand lists live in `Module::asm_operands` (see `AsmOperand`). The architecture tables do
//! not take part yet: clobbers are recorded as written, not inferred.

use smallvec::SmallVec;

use crate::{
    lexer::Tok,
    parser::{
        convert::dialect::{ConvertResult, IrConverter, Item, OpConv},
        cst::{NodeId, node::NodeKind},
        ir::{
            attr::AttrValue,
            ids::{AttrId, BlockId, TypeId},
            loc::TokenSpanIndex,
            op::RegionKind,
            operands::{AsmMem, AsmMemTerm, AsmOperand},
        },
    },
};
use dark_lang_common::value_store::Radix;

use super::AsmDialect;

const NO_SPAN: TokenSpanIndex = TokenSpanIndex::INVALID;

impl IrConverter for AsmDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match name {
            "asm.block" => block(cx),
            _ => return ConvertResult::Skip,
        }
        ConvertResult::Success
    }
}

fn str_list(cx: &mut OpConv, items: &[String]) -> AttrId {
    let values: Vec<AttrValue> = items
        .iter()
        .map(|s| AttrValue::Str(cx.string_id(s), NO_SPAN))
        .collect();
    cx.intern_attr(AttrValue::List(values, NO_SPAN))
}

/// `{reg = "x0"}` / `{reg = "$a", class = "gp64"}`
fn register_entry(cx: &mut OpConv, reg: &str, class: Option<&str>) -> AttrValue {
    let mut fields = Vec::new();
    let (reg_key, class_key) = (cx.key("reg"), cx.key("class"));
    let r = cx.str_attr(reg);
    fields.push((reg_key, r));
    if let Some(class) = class {
        let c = cx.str_attr(class);
        fields.push((class_key, c));
    }
    AttrValue::Dict(fields, NO_SPAN)
}

fn block(cx: &mut OpConv) {
    // the architecture is the second `Name` (the first is `asm.block`)
    let names = cx.find_all(NodeKind::Name);
    if let Some(&arch) = names.get(1) {
        let text = cx.name_text(arch);
        let attr = cx.str_attr(&text);
        cx.set_attr("arch", attr);
    }

    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut out_types: Vec<TypeId> = Vec::new();
    for list in cx.find_all(NodeKind::AsmBindingList) {
        let is_out = cx.tokens_of(list).first().map(|&t| cx.token_text(t)) == Some("outs".into());
        for b in cx.children(list) {
            if cx.kind(b) != NodeKind::AsmBinding {
                continue;
            }
            let parts = cx.children(b);
            let reg = parts
                .iter()
                .copied()
                .find(|&n| cx.kind(n) == NodeKind::RegName)
                .map(|n| cx.text_of(n))
                .unwrap_or_default();
            // the class word in front of a virtual register
            let class = parts
                .iter()
                .copied()
                .find(|&n| cx.kind(n) == NodeKind::Name)
                .map(|n| cx.name_text(n));
            let entry = register_entry(cx, &reg, class.as_deref());
            if is_out {
                outputs.push(entry);
                let ty = parts
                    .iter()
                    .copied()
                    .find(|&n| {
                        matches!(
                            cx.kind(n),
                            NodeKind::BuiltinType
                                | NodeKind::Type
                                | NodeKind::TypeRef
                                | NodeKind::FuncType
                        )
                    })
                    .map(|n| cx.ty(n))
                    .unwrap_or(TypeId::POISON);
                out_types.push(ty);
            } else {
                inputs.push(entry);
                if let Some(v) = cx.find_in(b, NodeKind::ValueUse) {
                    cx.operand(v, None);
                }
            }
        }
    }
    if !inputs.is_empty() {
        let list = cx.intern_attr(AttrValue::List(inputs, NO_SPAN));
        cx.set_attr("inputs", list);
    }
    if !outputs.is_empty() {
        let list = cx.intern_attr(AttrValue::List(outputs, NO_SPAN));
        cx.set_attr("outputs", list);
    }

    if let Some(clobbers) = cx.find(NodeKind::ClobberList) {
        let regs: Vec<String> = cx
            .children(clobbers)
            .into_iter()
            .filter(|&n| cx.kind(n) == NodeKind::RegName)
            .map(|n| cx.text_of(n))
            .collect();
        let list = str_list(cx, &regs);
        cx.set_attr("clobbers", list);
        if cx
            .tokens_of(clobbers)
            .iter()
            .any(|&t| cx.token_text(t) == "exact")
        {
            let unit = cx.intern_attr(AttrValue::Unit(NO_SPAN));
            cx.set_attr("exact_clobbers", unit);
        }
    }

    // `volatile`, `pure`, `readonly`
    for t in cx.tokens() {
        let text = cx.token_text(t);
        if matches!(text.as_str(), "volatile" | "pure" | "readonly") {
            let unit = cx.intern_attr(AttrValue::Unit(NO_SPAN));
            cx.set_attr(&text, unit);
        }
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }

    if let Some(body) = cx.find(NodeKind::AsmBody) {
        let region_block = cx.new_block_region(RegionKind::Asm);
        for item in cx.children(body) {
            match cx.kind(item) {
                NodeKind::AsmInst => instruction(cx, region_block, item),
                NodeKind::AsmLabel => label(cx, region_block, item),
                NodeKind::AsmDirective => directive(cx, region_block, item),
                NodeKind::AsmRawInst => raw(cx, region_block, item),
                _ => {}
            }
        }
    }
    cx.results(&out_types);
    // Derive and stamp ISA-based `OpFlags` onto every child op and onto the `asm.block` itself
    // once at conversion time so purity verification, optimization passes, and VM isolation read
    // them in O(1) without re-analyzing the body.
    cx.with_module_mut(|ctx, module, id| {
        crate::parser::passes::asm_to_llvm::stamp_asm_block_flags(ctx, module, id);
    });
}

fn instruction(cx: &mut OpConv, block: BlockId, item: NodeId) {
    let at = cx.at_node(item);
    let mut predicate = None;
    let mut result: Option<AsmOperand> = None;
    let mut prefixes = Vec::new();
    let mut mnemonic = String::new();
    let mut operands: Vec<AsmOperand> = Vec::new();
    let mut decorators: Vec<(usize, String)> = Vec::new();

    for part in cx.children(item) {
        match cx.kind(part) {
            NodeKind::AsmPredicate => predicate = Some(cx.text_of(part)),
            NodeKind::AsmResult => {
                result = cx.children(part).into_iter().find_map(|r| operand(cx, r));
            }
            NodeKind::AsmPrefix => prefixes.push(cx.text_of(part)),
            NodeKind::Name => mnemonic = cx.name_text(part),
            NodeKind::OperandList => {
                for o in cx.children(part) {
                    if cx.kind(o) == NodeKind::AsmDecorator {
                        // belongs to the operand before it
                        decorators.push((operands.len().saturating_sub(1), cx.text_of(o)));
                    } else if let Some(op) = operand(cx, o) {
                        operands.push(op);
                    }
                }
            }
            _ => {}
        }
    }

    // `%r = Op ...`: the result is the first operand, and `result_first` says it was written before the opcode
    let result_first = result.is_some();
    if let Some(r) = result {
        operands.insert(0, r);
        for (at, _) in decorators.iter_mut() {
            *at += 1;
        }
    }
    let op = cx.child_op(block, "asm.inst", at);
    if result_first {
        let flag = cx.intern_attr(AttrValue::Bool(true, NO_SPAN));
        cx.set_attr_on(op, "result_first", flag);
    }
    let m = cx.str_attr(&mnemonic);
    cx.set_attr_on(op, "mnemonic", m);
    if !prefixes.is_empty() {
        let list = str_list(cx, &prefixes);
        cx.set_attr_on(op, "prefixes", list);
    }
    if let Some(p) = predicate {
        let a = cx.str_attr(&p);
        cx.set_attr_on(op, "predicate", a);
    }
    if !decorators.is_empty() {
        let (index_key, text_key) = (cx.key("operand"), cx.key("text"));
        let entries: Vec<AttrValue> = decorators
            .iter()
            .map(|(i, text)| {
                let id = cx.int_id(*i as i128);
                let idx = cx.intern_attr(AttrValue::Int(id, NO_SPAN));
                let t = cx.str_attr(text);
                AttrValue::Dict(vec![(index_key, idx), (text_key, t)], NO_SPAN)
            })
            .collect();
        let list = cx.intern_attr(AttrValue::List(entries, NO_SPAN));
        cx.set_attr_on(op, "decorators", list);
    }
    let payload = cx.store_asm_operands(operands);
    cx.set_payload_on(op, payload);
}

fn label(cx: &mut OpConv, block: BlockId, item: NodeId) {
    let at = cx.at_node(item);
    let name: String = cx
        .tokens_of(item)
        .into_iter()
        .filter(|&t| cx.token_kind(t) != Tok::Colon)
        .map(|t| cx.token_text(t))
        .collect();
    let op = cx.child_op(block, "asm.label", at);
    let n = cx.str_attr(&name);
    cx.set_attr_on(op, "name", n);
}

fn directive(cx: &mut OpConv, block: BlockId, item: NodeId) {
    let at = cx.at_node(item);
    let name = cx
        .find_in(item, NodeKind::Name)
        .map(|n| cx.name_text(n))
        .unwrap_or_default();
    let mut operands = Vec::new();
    let mut comma = false;
    if let Some(list) = cx.find_in(item, NodeKind::OperandList) {
        comma = cx
            .tokens_of(list)
            .iter()
            .any(|&t| cx.token_kind(t) == Tok::Comma);
        for o in cx.children(list) {
            if let Some(op) = operand(cx, o) {
                operands.push(op);
            }
        }
    }
    let op = cx.child_op(block, "asm.directive", at);
    let n = cx.str_attr(&name);
    cx.set_attr_on(op, "name", n);
    if comma {
        let unit = cx.intern_attr(AttrValue::Unit(NO_SPAN));
        cx.set_attr_on(op, "comma", unit);
    }
    let payload = cx.store_asm_operands(operands);
    cx.set_payload_on(op, payload);
}

/// `.inst 0xd503201f`: already encoded words, kept as integers.
fn raw(cx: &mut OpConv, block: BlockId, item: NodeId) {
    let at = cx.at_node(item);
    let mut words = Vec::new();
    if let Some(list) = cx.find_in(item, NodeKind::OperandList) {
        for o in cx.children(list) {
            if cx.kind(o) != NodeKind::Literal {
                continue;
            }
            if let Some(&t) = cx
                .tokens_of(o)
                .iter()
                .find(|&&t| cx.token_kind(t) == Tok::IntLiteral)
            {
                words.push(AttrValue::Int(cx.int_literal(t), NO_SPAN));
            }
        }
    }
    let op = cx.child_op(block, "asm.raw", at);
    let list = cx.intern_attr(AttrValue::List(words, NO_SPAN));
    cx.set_attr_on(op, "words", list);
}

// MARK: Operands

fn radix_of(text: &str) -> Radix {
    let t = text.to_ascii_lowercase();
    if t.starts_with("0x") {
        Radix::Hexadecimal
    } else if t.starts_with("0b") {
        Radix::Binary
    } else if t.starts_with("0o") {
        Radix::Octal
    } else {
        Radix::Decimal
    }
}

/// `#8`, `-4`, `0x10`, `1.5`, `"text"` -> an immediate or a string.
fn literal(cx: &mut OpConv, node: NodeId) -> Option<AsmOperand> {
    let (mut hash, mut neg) = (false, false);
    for t in cx.tokens_of(node) {
        match cx.token_kind(t) {
            Tok::Hash => hash = true,
            Tok::Minus => neg = true,
            Tok::Plus => {}
            Tok::IntLiteral => {
                let radix = radix_of(&cx.token_text(t));
                return Some(AsmOperand::Imm {
                    id: cx.int_literal(t),
                    ty: TypeId::INVALID,
                    radix,
                    neg,
                    hash,
                    span: NO_SPAN,
                });
            }
            Tok::RealLiteral => {
                return Some(AsmOperand::Real {
                    id: cx.real_literal(t),
                    ty: TypeId::INVALID,
                    neg,
                    hash,
                    span: NO_SPAN,
                });
            }
            Tok::StringLiteral => {
                return Some(AsmOperand::Str(cx.string_literal(t), NO_SPAN));
            }
            _ => {
                let at = cx.loc_of(node);
                cx.unsupported(at, "this literal in assembly");
                return None;
            }
        }
    }
    None
}

fn shift(
    cx: &mut OpConv,
    node: NodeId,
) -> Option<(
    dark_lang_common::value_store::IdentifierId,
    Option<dark_lang_common::value_store::IntId>,
    bool,
)> {
    let tokens = cx.tokens_of(node);
    let kind = cx.ident(&cx.token_text(*tokens.first()?));
    let hash = tokens
        .iter()
        .any(|&t| cx.token_kind(t) == Tok::Hash);
    let amount = tokens
        .iter()
        .find(|&&t| cx.token_kind(t) == Tok::IntLiteral)
        .map(|&t| cx.int_literal(t));
    Some((kind, amount, hash))
}

fn operand(cx: &mut OpConv, node: NodeId) -> Option<AsmOperand> {
    Some(match cx.kind(node) {
        NodeKind::RegName => AsmOperand::Reg(cx.ident(&cx.text_of(node)), NO_SPAN),
        NodeKind::AsmRegList => {
            let regs: SmallVec<[_; 4]> = cx
                .children(node)
                .into_iter()
                .filter(|&n| cx.kind(n) == NodeKind::RegName)
                .map(|n| (cx.ident(&cx.text_of(n)), NO_SPAN))
                .collect();
            AsmOperand::RegList(regs)
        }
        NodeKind::Literal => return literal(cx, node),
        NodeKind::AsmSymImm => AsmOperand::SymbolicImm(cx.ident(&cx.text_of(node))),
        NodeKind::AsmShift => {
            let (kind, amount, hash) = shift(cx, node)?;
            AsmOperand::Shift {
                kind,
                amount,
                hash,
                span: NO_SPAN,
            }
        }
        NodeKind::AsmMemAddr => AsmOperand::Mem(Box::new(mem(cx, node)?)),
        NodeKind::SymboldRef => {
            let path: SmallVec<[_; 1]> = cx
                .children(node)
                .into_iter()
                .filter(|&n| cx.kind(n) == NodeKind::Name)
                .map(|n| (cx.ident(&cx.name_text(n)), NO_SPAN))
                .collect();
            AsmOperand::SymbolRef(path)
        }
        NodeKind::Name => AsmOperand::Label(cx.ident(&cx.text_of(node)), NO_SPAN),
        NodeKind::Error => return None,
        _ => {
            let at = cx.loc_of(node);
            cx.unsupported(at, "this operand");
            return None;
        }
    })
}

/// `[x0, #8]!`, `[rbx + rcx*4 + 8] : i64`, `8(a1)`.
fn mem(cx: &mut OpConv, node: NodeId) -> Option<AsmMem> {
    let items = cx.items_of(node);
    let bracketed =
        matches!(items.first(), Some(Item::Token(t)) if cx.token_kind(*t) == Tok::LBracket);
    let mut m = AsmMem {
        ty: TypeId::INVALID,
        terms: SmallVec::new(),
        writeback: false,
        disp_form: !bracketed,
        span: NO_SPAN,
    };

    let mut comma = false;
    let mut after_colon = false;
    for item in items {
        match item {
            Item::Token(t) => match cx.token_kind(t) {
                Tok::Comma => comma = true,
                Tok::Colon => after_colon = true,
                _ => {}
            },
            Item::Node(n) => {
                if after_colon {
                    m.ty = cx.ty(n);
                    after_colon = false;
                    continue;
                }
                match cx.kind(n) {
                    NodeKind::AsmPreIndex => m.writeback = true,
                    _ => {
                        term(cx, n, false, comma, &mut m.terms)?;
                        comma = false;
                    }
                }
            }
        }
    }
    Some(m)
}

/// One component of a memory operand, flattening `a + b*4 - 8`.
fn term(
    cx: &mut OpConv,
    node: NodeId,
    neg: bool,
    comma: bool,
    out: &mut SmallVec<[AsmMemTerm; 3]>,
) -> Option<()> {
    match cx.kind(node) {
        NodeKind::RegName => out.push(AsmMemTerm::Reg {
            name: cx.ident(&cx.text_of(node)),
            neg,
            comma,
            span: NO_SPAN,
        }),
        NodeKind::Literal => match literal(cx, node)? {
            AsmOperand::Imm {
                id, neg: n, hash, ..
            } => out.push(AsmMemTerm::Imm {
                value: id,
                neg: neg ^ n,
                hash,
                comma,
                span: NO_SPAN,
            }),
            _ => {
                let at = cx.loc_of(node);
                cx.unsupported(at, "this term in a memory operand");
                return None;
            }
        },
        NodeKind::AsmShift => {
            let (kind, amount, hash) = shift(cx, node)?;
            out.push(AsmMemTerm::Shift {
                kind,
                amount,
                hash,
                span: NO_SPAN,
            });
        }
        NodeKind::Name => out.push(AsmMemTerm::Symbol {
            name: cx.ident(&cx.text_of(node)),
            comma,
            span: NO_SPAN,
        }),
        NodeKind::Paren => {
            let inner = cx.children(node).into_iter().next()?;
            term(cx, inner, neg, comma, out)?;
        }
        NodeKind::InfixOp => {
            let items = cx.items_of(node);
            let operator = items.iter().find_map(|i| match i {
                Item::Token(t) => Some(cx.token_text(*t)),
                _ => None,
            })?;
            let nodes: Vec<NodeId> = items
                .iter()
                .filter_map(|i| match i {
                    Item::Node(n) => Some(*n),
                    _ => None,
                })
                .collect();
            let [lhs, rhs] = nodes.as_slice() else {
                return None;
            };
            match operator.as_str() {
                "+" => {
                    term(cx, *lhs, neg, comma, out)?;
                    term(cx, *rhs, neg, false, out)?;
                }
                "-" => {
                    term(cx, *lhs, neg, comma, out)?;
                    term(cx, *rhs, !neg, false, out)?;
                }
                "*" => {
                    // a register times a constant, in either order
                    let (reg, scale) = match (cx.kind(*lhs), cx.kind(*rhs)) {
                        (NodeKind::RegName, NodeKind::Literal) => (*lhs, *rhs),
                        (NodeKind::Literal, NodeKind::RegName) => (*rhs, *lhs),
                        _ => {
                            let at = cx.loc_of(node);
                            cx.unsupported(at, "this scaled term");
                            return None;
                        }
                    };
                    let AsmOperand::Imm { id, .. } = literal(cx, scale)? else {
                        return None;
                    };
                    out.push(AsmMemTerm::Scaled {
                        reg: cx.ident(&cx.text_of(reg)),
                        scale: id,
                        comma,
                        span: NO_SPAN,
                    });
                }
                _ => {
                    let at = cx.loc_of(node);
                    cx.unsupported(at, "this operator in a memory operand");
                    return None;
                }
            }
        }
        NodeKind::Error => return None,
        _ => {
            let at = cx.loc_of(node);
            cx.unsupported(at, "this term in a memory operand");
            return None;
        }
    }
    Some(())
}
