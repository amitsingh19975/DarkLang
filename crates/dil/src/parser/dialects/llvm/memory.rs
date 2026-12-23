//! The memory ops of the `llvm` dialect, in MLIR's own syntax, and what they are for the VM and the JIT.
//!
//! ```text
//! %v = llvm.load %p {alignment = 8 : i64} : !llvm.ptr -> i64
//! llvm.store %v, %p : i64, !llvm.ptr
//! %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32          the address `%i` values of `i32` further on
//! %f = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i8, i32)>     the address of a part
//! %p = llvm.alloca %n x i32 : (i64) -> !llvm.ptr
//! %p = llvm.mlir.zero : !llvm.ptr
//! %i = llvm.ptrtoint %p : !llvm.ptr to i64        %p = llvm.inttoptr %i : i64 to !llvm.ptr
//! %o = llvm.atomicrmw add %p, %v seq_cst : !llvm.ptr, i32
//! %r = llvm.cmpxchg %p, %expected, %new seq_cst seq_cst : !llvm.ptr, i32      `%r` is `{old, swapped}`
//! llvm.mlir.global constant @t(dense<[1.0, 2.0]> : tensor<2xf32>) : !llvm.array<2 x f32>      %a = llvm.mlir.addressof @t : !llvm.ptr
//! ```
//!
//! A GEP index or an `alloca` count may be an `index` here (the IR's own addresses are that); it is cast to an address-wide integer when the op goes to
//! MLIR. A GEP of an aggregate with several indices goes to MLIR as the byte offset the IR's layout gives (`ir::layout`), so that the JIT and the VM agree.

use crate::parser::dialects::memref::mlir::descriptor_of;
use std::fmt;

use dark_lang_common::index::Index as _;

use crate::{
    lexer::Tok::*,
    parser::{
        convert::dialect::{ConvertResult, Item, OpConv},
        cst::{
            dialect::CstParserResult,
            node::NodeKind,
            parser::Parser,
        },
        declarative::{Arity, Constraint, OpSpec, OperandSpec, ResultSpec, TypeRule},
        ir::{
            attr::AttrValue,
            context::Context,
            dumper::Writer,
            flags::OpFlags,
            ids::{OpId, TypeId},
            loc::TokenSpanIndex,
            mlir::{MlirAttr, MlirEmit, MlirValue, operands_of, result_type},
            module::Module,
            op::Op,
            types::{Field, Type},
        },
    },
};

use super::vm::{int_of, raw_indices};
use crate::parser::ir::layout::field_offsets_cached;
use crate::parser::ir::types::StructLayout;

const fn one(name: &'static str, constraint: Constraint, ty: TypeRule) -> OperandSpec {
    OperandSpec {
        name,
        arity: Arity::One,
        constraint,
        ty,
    }
}

const fn result(ty: TypeRule, constraint: Constraint) -> ResultSpec {
    ResultSpec {
        name: "res",
        ty,
        constraint,
    }
}

static LOAD: OpSpec = OpSpec {
    name: "llvm.load",
    operands: &[one("addr", Constraint::Ptr, TypeRule::Free)],
    results: &[result(TypeRule::Free, Constraint::Sized)],
    format: "$addr attr-dict : type($addr) -> type($res)",
    flags: OpFlags::MAY_LOAD.union(OpFlags::MAY_TRAP),
    hidden: &[],
    type_attrs: &[],
};

static STORE: OpSpec = OpSpec {
    name: "llvm.store",
    operands: &[
        one("value", Constraint::Sized, TypeRule::Free),
        one("addr", Constraint::Ptr, TypeRule::Free),
    ],
    results: &[],
    format: "$value, $addr attr-dict : type($value), type($addr)",
    flags: OpFlags::MAY_STORE.union(OpFlags::MAY_TRAP),
    hidden: &[],
    type_attrs: &[],
};

static PTRTOINT: OpSpec = OpSpec {
    name: "llvm.ptrtoint",
    operands: &[one("arg", Constraint::Ptr, TypeRule::Free)],
    results: &[result(TypeRule::Free, Constraint::IntLike)],
    format: "$arg attr-dict : type($arg) to type($res)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static INTTOPTR: OpSpec = OpSpec {
    name: "llvm.inttoptr",
    operands: &[one("arg", Constraint::IntLike, TypeRule::Free)],
    results: &[result(TypeRule::Free, Constraint::Ptr)],
    format: "$arg attr-dict : type($arg) to type($res)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static ZERO: OpSpec = OpSpec {
    name: "llvm.mlir.zero",
    operands: &[],
    results: &[result(TypeRule::Free, Constraint::Any)],
    format: "attr-dict : type($res)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static ALL: &[&OpSpec] = &[&LOAD, &STORE, &PTRTOINT, &INTTOPTR, &ZERO];

pub(super) fn find(name: &str) -> Option<&'static OpSpec> {
    ALL.iter().copied().find(|s| s.name == name)
}

pub(super) const GEP: &str = "llvm.getelementptr";
pub(super) const ALLOCA: &str = "llvm.alloca";
pub(super) const RMW: &str = "llvm.atomicrmw";
pub(super) const CAS: &str = "llvm.cmpxchg";
pub(super) const GLOBAL: &str = "llvm.mlir.global";
pub(super) const ADDRESSOF: &str = "llvm.mlir.addressof";
pub(super) const EXTRACT: &str = "llvm.extractvalue";
pub(super) const INSERT: &str = "llvm.insertvalue";

/// The ops this file knows the syntax of.
pub(super) fn handles(name: &str) -> bool {
    find(name).is_some()
        || matches!(name, GEP | ALLOCA | RMW | CAS | GLOBAL | ADDRESSOF | EXTRACT | INSERT)
}

/// What an op of this file does to memory (and what else it may do).
pub(super) fn flags(name: &str) -> Option<OpFlags> {
    Some(match name {
        GEP | ADDRESSOF | EXTRACT | INSERT => OpFlags::PURE,
        ALLOCA => OpFlags::empty(),
        RMW | CAS => OpFlags::MAY_LOAD | OpFlags::MAY_STORE | OpFlags::MAY_TRAP,
        GLOBAL => OpFlags::SYMBOL | OpFlags::PURE,
        _ => return find(name).map(|s| s.flags),
    })
}

/// LLVM's `AtomicBinOp`, by the word MLIR writes.
const BIN_OPS: &[(&str, i64)] = &[
    ("xchg", 0),
    ("add", 1),
    ("sub", 2),
    ("_and", 3),
    ("nand", 4),
    ("_or", 5),
    ("xor", 6),
    ("max", 7),
    ("min", 8),
    ("umax", 9),
    ("umin", 10),
    ("fadd", 11),
    ("fsub", 12),
    ("fmax", 13),
    ("fmin", 14),
    ("uinc_wrap", 15),
    ("udec_wrap", 16),
    ("usub_cond", 17),
    ("usub_sat", 18),
    ("fmaximum", 19),
    ("fminimum", 20),
];

/// LLVM's `AtomicOrdering`.
pub(super) const ORDERINGS: &[(&str, i64)] = &[
    ("not_atomic", 0),
    ("unordered", 1),
    ("monotonic", 2),
    ("acquire", 4),
    ("release", 5),
    ("acq_rel", 6),
    ("seq_cst", 7),
];

// MARK: Parsing

fn type_clause_list(p: &mut Parser) {
    let m = p.start();
    p.expect(Colon);
    p.types();
    m.complete(p, NodeKind::TypeSign);
}

pub(super) fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    if let Some(spec) = find(name) {
        return crate::parser::declarative::parse(p, spec);
    }
    match name {
        GEP => {
            // `inbounds`, `nusw`, `nuw`
            while p.at(Identifier) {
                p.bump_any();
            }
            p.value_use();
            p.expect(LBracket);
            p.delimited(RBracket, Some(Comma), |p| {
                if p.at(Percentage) {
                    p.value_use();
                } else {
                    p.eat(Minus);
                    p.expect(IntLiteral);
                }
            });
            p.opt_attr_dict();
            let m = p.start();
            p.expect(Colon);
            p.expect(LParen);
            p.delimited(RParen, Some(Comma), |p| {
                p.ty();
            });
            p.expect(Arrow);
            p.ty();
            while p.eat(Comma) {
                p.ty();
            }
            m.complete(p, NodeKind::TypeSign);
        }
        ALLOCA => {
            p.value_use();
            p.expect_kw("x");
            p.ty();
            p.opt_attr_dict();
            let m = p.start();
            p.expect(Colon);
            p.expect(LParen);
            p.delimited(RParen, Some(Comma), |p| {
                p.ty();
            });
            p.expect(Arrow);
            p.ty();
            m.complete(p, NodeKind::TypeSign);
        }
        RMW => {
            p.expect(Identifier);
            p.value_use();
            p.expect(Comma);
            p.value_use();
            while p.at(Identifier) {
                p.bump_any();
            }
            p.opt_attr_dict();
            type_clause_list(p);
        }
        CAS => {
            p.value_use();
            p.expect(Comma);
            p.value_use();
            p.expect(Comma);
            p.value_use();
            while p.at(Identifier) {
                p.bump_any();
            }
            p.opt_attr_dict();
            type_clause_list(p);
        }
        GLOBAL => {
            while p.at(Identifier) {
                p.bump_any();
            }
            p.symbol_ref();
            if p.eat(LParen) {
                if !p.at(RParen) {
                    let init = p.start();
                    p.attr_value();
                    init.complete(p, NodeKind::ExprList);
                }
                p.expect(RParen);
            }
            p.opt_attr_dict();
            p.colon_type();
        }
        ADDRESSOF => {
            p.symbol_ref();
            p.colon_type();
        }
        EXTRACT | INSERT => {
            p.value_use();
            if name == INSERT {
                p.expect(Comma);
                p.value_use();
            }
            p.expect(LBracket);
            p.delimited(RBracket, Some(Comma), |p| {
                p.expect(IntLiteral);
            });
            p.opt_attr_dict();
            p.colon_type();
        }
        _ => return CstParserResult::Skip,
    }
    CstParserResult::Success
}

// MARK: Converting

fn is_type_node(kind: NodeKind) -> bool {
    matches!(
        kind,
        NodeKind::BuiltinType
            | NodeKind::Type
            | NodeKind::TypeRef
            | NodeKind::FuncType
            | NodeKind::SymbolType
    )
}

/// The types of the `TypeSign` of the op, in order.
fn sign_types(cx: &mut OpConv<'_, '_>) -> Vec<TypeId> {
    let Some(sign) = cx.find(NodeKind::TypeSign) else {
        return Vec::new();
    };
    let nodes: Vec<_> = cx
        .children(sign)
        .into_iter()
        .filter(|&c| is_type_node(cx.kind(c)))
        .collect();
    nodes.into_iter().map(|n| cx.ty(n)).collect()
}

fn word_attr(cx: &mut OpConv<'_, '_>, table: &[(&str, i64)], word: &str) -> Option<crate::parser::ir::ids::AttrId> {
    let code = table.iter().find(|(w, _)| *w == word)?.1;
    let i64t = cx.intern_type(Type::Integer(64));
    let id = cx.int_id(i128::from(code));
    let inner = cx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    Some(cx.typed_attr(inner, i64t))
}

/// The identifiers after the op's name (`add`, `seq_cst`, `constant`), in order.
fn words(cx: &OpConv<'_, '_>) -> Vec<String> {
    cx.items()
        .into_iter()
        .filter_map(|i| match i {
            Item::Token(t) if cx.token_kind(t) == Identifier => Some(cx.token_text(t)),
            _ => None,
        })
        .filter(|w| !w.contains('.'))
        .collect()
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    if let Some(spec) = find(name) {
        crate::parser::declarative::convert(cx, spec);
        return ConvertResult::Success;
    }
    match name {
        GEP => convert_gep(cx),
        ALLOCA => {
            let types = sign_types(cx);
            let elem = cx
                .nodes()
                .into_iter()
                .find(|&n| is_type_node(cx.kind(n)));
            let (Some(elem), Some(count)) = (elem, cx.find(NodeKind::ValueUse)) else {
                return ConvertResult::Success;
            };
            let elem = cx.ty(elem);
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            let attr = cx.type_attr(elem);
            cx.set_attr("elem_type", attr);
            cx.operand(count, types.first().copied());
            if let Some(&ptr) = types.get(1) {
                cx.results(&[ptr]);
            }
            ConvertResult::Success
        }
        RMW => {
            let types = sign_types_list(cx);
            let uses = cx.find_all(NodeKind::ValueUse);
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            let w = words(cx);
            if let Some(a) = w.first().and_then(|w| word_attr(cx, BIN_OPS, w)) {
                cx.set_attr("bin_op", a);
            } else if let Some(first) = w.first() {
                let at = cx.at();
                cx.unsupported(at, &format!("the atomic update `{first}`"));
            }
            let ordering = w.iter().skip(1).find_map(|w| word_attr(cx, ORDERINGS, w));
            if let Some(a) = ordering {
                cx.set_attr("ordering", a);
            }
            for (i, n) in uses.into_iter().enumerate() {
                cx.operand(n, types.get(i).copied());
            }
            if let Some(&value) = types.get(1) {
                cx.results(&[value]);
            }
            ConvertResult::Success
        }
        CAS => {
            let types = sign_types_list(cx);
            let uses = cx.find_all(NodeKind::ValueUse);
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            let w = words(cx);
            let orders: Vec<_> = w.iter().filter_map(|w| word_attr(cx, ORDERINGS, w)).collect();
            if let Some(&a) = orders.first() {
                cx.set_attr("success_ordering", a);
            }
            if let Some(&a) = orders.get(1) {
                cx.set_attr("failure_ordering", a);
            }
            for (i, n) in uses.into_iter().enumerate() {
                cx.operand(n, types.get(i.min(1)).copied());
            }
            if let Some(&value) = types.get(1) {
                let i1 = cx.intern_type(Type::Integer(1));
                let fields = [value, i1]
                    .into_iter()
                    .enumerate()
                    .map(|(i, ty)| Field {
                        name: cx.string_id(&i.to_string()),
                        ty,
                    })
                    .collect();
                let pair = cx.intern_type(Type::Struct { fields, layout: crate::parser::ir::types::StructLayout::empty() });
                cx.results(&[pair]);
            }
            ConvertResult::Success
        }
        GLOBAL => {
            if let Some(sym) = cx.find(NodeKind::SymboldRef) {
                if let Some(name_node) = cx.find_in(sym, NodeKind::Name) {
                    let text = cx.name_text(name_node);
                    let at = cx.at_node(name_node);
                    cx.set_sym_name_at(&text, at);
                    let attr = cx.str_attr(&text);
                    cx.set_attr("sym_name", attr);
                }
            }
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            for w in words(cx) {
                if w == "constant" {
                    let unit = cx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
                    cx.set_attr("constant", unit);
                } else if w == "thread_local" {
                    let unit = cx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
                    cx.set_attr("thread_local", unit);
                } else {
                    let attr = cx.str_attr(&w);
                    cx.set_attr("linkage", attr);
                }
            }
            let init = cx
                .children(cx.node())
                .into_iter()
                .find(|&n| cx.kind(n) == NodeKind::ExprList)
                .and_then(|l| cx.children(l).into_iter().next());
            if let Some(init) = init {
                let value = cx.attr(init);
                cx.set_attr("value", value);
            }
            if let Some(ty) = cx.colon_type() {
                let attr = cx.type_attr(ty);
                cx.set_attr("global_type", attr);
            }
            cx.results(&[]);
            ConvertResult::Success
        }
        EXTRACT | INSERT => {
            let uses = cx.find_all(NodeKind::ValueUse);
            let positions: Vec<i64> = cx
                .items()
                .into_iter()
                .filter_map(|i| match i {
                    Item::Token(t) if cx.token_kind(t) == IntLiteral => {
                        cx.token_text(t).replace('_', "").parse().ok()
                    }
                    _ => None,
                })
                .collect();
            let Some(container) = cx.colon_type() else {
                return ConvertResult::Success;
            };
            // the type the positions lead to
            let mut part = container;
            for &i in &positions {
                part = match cx.type_of(part) {
                    Some(Type::Struct { fields, .. }) => match fields.get(i as usize) {
                        Some(f) => f.ty,
                        None => break,
                    },
                    Some(Type::Array { elem, .. }) => elem,
                    _ => break,
                };
            }
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            let i64t = cx.intern_type(Type::Integer(64));
            let values = positions
                .iter()
                .map(|&n| AttrValue::Int(cx.int_id(i128::from(n)), TokenSpanIndex::INVALID))
                .collect();
            let array = cx.intern_attr(AttrValue::DenseArray {
                elem: i64t,
                values,
                span: TokenSpanIndex::INVALID,
            });
            cx.set_attr("position", array);
            if name == INSERT {
                // `llvm.insertvalue %value, %container[…]`: the container is the first operand
                if let [value, held] = uses[..] {
                    cx.operand(held, Some(container));
                    cx.operand(value, Some(part));
                }
                cx.results(&[container]);
            } else {
                if let [held] = uses[..] {
                    cx.operand(held, Some(container));
                }
                cx.results(&[part]);
            }
            ConvertResult::Success
        }
        ADDRESSOF => {
            if let Some(sym) = cx.find(NodeKind::SymboldRef) {
                let value = cx.attr(sym);
                cx.set_attr("global_name", value);
            }
            let ptr = cx.colon_type().unwrap_or_else(|| cx.intern_type(Type::Ptr));
            cx.results(&[ptr]);
            ConvertResult::Success
        }
        _ => ConvertResult::Skip,
    }
}

fn sign_types_list(cx: &mut OpConv<'_, '_>) -> Vec<TypeId> {
    cx.colon_types()
}

enum Part {
    Dynamic(crate::parser::cst::NodeId),
    Constant(i64),
}

fn convert_gep(cx: &mut OpConv<'_, '_>) -> ConvertResult {
    let mut inside = false;
    let mut negative = false;
    let mut base = None;
    let mut parts = Vec::new();
    for item in cx.items() {
        match item {
            Item::Token(t) => match cx.token_kind(t) {
                LBracket => inside = true,
                RBracket => inside = false,
                Minus if inside => negative = true,
                IntLiteral if inside => {
                    let n = cx.token_text(t).replace('_', "").parse::<i64>().unwrap_or(0);
                    parts.push(Part::Constant(if negative { -n } else { n }));
                    negative = false;
                }
                _ => {}
            },
            Item::Node(n) if cx.kind(n) == NodeKind::ValueUse => {
                if base.is_none() {
                    base = Some(n);
                } else {
                    parts.push(Part::Dynamic(n));
                }
            }
            Item::Node(_) => {}
        }
    }
    let types = sign_types(cx);
    let dynamic = parts
        .iter()
        .filter(|p| matches!(p, Part::Dynamic(_)))
        .count();
    let (Some(base), true) = (base, types.len() == 3 + dynamic) else {
        let at = cx.at();
        cx.unsupported(at, "a getelementptr whose types do not match its indices");
        return ConvertResult::Success;
    };
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    if words(cx).iter().any(|w| w == "inbounds") {
        let unit = cx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
        cx.set_attr("inbounds", unit);
    }
    cx.operand(base, Some(types[0]));
    let i32t = cx.intern_type(Type::Integer(32));
    let mut raw = Vec::new();
    let mut seen = 0;
    for part in parts {
        match part {
            Part::Dynamic(n) => {
                seen += 1;
                cx.operand(n, Some(types[seen]));
                raw.push(i32::MIN);
            }
            Part::Constant(n) => raw.push(n as i32),
        }
    }
    let values = raw
        .into_iter()
        .map(|n| AttrValue::Int(cx.int_id(i128::from(n)), TokenSpanIndex::INVALID))
        .collect();
    let array = cx.intern_attr(AttrValue::DenseArray {
        elem: i32t,
        values,
        span: TokenSpanIndex::INVALID,
    });
    cx.set_attr("rawConstantIndices", array);
    let elem = cx.type_attr(types[types.len() - 1]);
    cx.set_attr("elem_type", elem);
    cx.results(&[types[types.len() - 2]]);
    ConvertResult::Success
}

// MARK: Printing

fn attr<'c>(ctx: &'c Context, module: &Module, op: &Op, key: &str) -> Option<&'c AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => ctx.get_attr(items.iter().find(|(k, _)| *k == key)?.1),
        _ => None,
    }
}

fn word_of(table: &[(&'static str, i64)], code: i128) -> Option<&'static str> {
    table.iter().find(|(_, c)| i128::from(*c) == code).map(|(w, _)| *w)
}

fn ty_of(w: &mut Writer<'_>, ctx: &Context, module: &Module, v: crate::parser::ir::ids::ValueId) -> fmt::Result {
    w.write_type(ctx, module, module.value(v).ty)
}

/// `None` for an op of this file that does not have the shape its syntax needs (it is printed as any op is).
pub(super) fn dump(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let name = module.get_string(op.name);
    if let Some(spec) = find(name) {
        return crate::parser::declarative::dump(w, ctx, module, op, spec);
    }
    let int = |key: &str| attr(ctx, module, op, key).and_then(|a| int_of(ctx, module, a));
    match name {
        GEP => {
            let AttrValue::Type(elem, _) = attr(ctx, module, op, "elem_type")? else {
                return None;
            };
            let raw = raw_indices(ctx, module, attr(ctx, module, op, "rawConstantIndices")?)?;
            let dynamic = raw.iter().filter(|r| r.is_none()).count();
            if op.operands.len() != 1 + dynamic || op.results.len() != 1 {
                return None;
            }
            Some((|| {
                w.write_str("llvm.getelementptr ")?;
                w.write_uses(module, &op.operands[..1])?;
                w.write_str("[")?;
                let mut next = 1;
                for (i, r) in raw.iter().enumerate() {
                    if i != 0 {
                        w.write_str(", ")?;
                    }
                    match r {
                        Some(n) => write!(w, "{n}")?,
                        None => {
                            w.write_uses(module, &op.operands[next..next + 1])?;
                            next += 1;
                        }
                    }
                }
                w.write_str("]")?;
                w.write_extra_attrs(ctx, module, op.attrs, &["elem_type", "rawConstantIndices"], " ")?;
                w.write_str(" : (")?;
                for (i, o) in op.operands.iter().enumerate() {
                    if i != 0 {
                        w.write_str(", ")?;
                    }
                    ty_of(w, ctx, module, o.value)?;
                }
                w.write_str(") -> ")?;
                ty_of(w, ctx, module, op.results[0].0)?;
                w.write_str(", ")?;
                w.write_type(ctx, module, *elem)
            })())
        }
        ALLOCA if op.operands.len() == 1 && op.results.len() == 1 => {
            let AttrValue::Type(elem, _) = attr(ctx, module, op, "elem_type")? else {
                return None;
            };
            Some((|| {
                w.write_str("llvm.alloca ")?;
                w.write_uses(module, &op.operands)?;
                w.write_str(" x ")?;
                w.write_type(ctx, module, *elem)?;
                w.write_extra_attrs(ctx, module, op.attrs, &["elem_type"], " ")?;
                w.write_str(" : (")?;
                ty_of(w, ctx, module, op.operands[0].value)?;
                w.write_str(") -> ")?;
                ty_of(w, ctx, module, op.results[0].0)
            })())
        }
        RMW if op.operands.len() == 2 && op.results.len() == 1 => {
            let word = word_of(BIN_OPS, int("bin_op")?)?;
            let order = word_of(ORDERINGS, int("ordering").unwrap_or(7))?;
            Some((|| {
                write!(w, "llvm.atomicrmw {word} ")?;
                w.write_uses(module, &op.operands)?;
                write!(w, " {order}")?;
                w.write_extra_attrs(ctx, module, op.attrs, &["bin_op", "ordering"], " ")?;
                w.write_str(" : ")?;
                ty_of(w, ctx, module, op.operands[0].value)?;
                w.write_str(", ")?;
                ty_of(w, ctx, module, op.operands[1].value)
            })())
        }
        CAS if op.operands.len() == 3 => {
            let success = word_of(ORDERINGS, int("success_ordering").unwrap_or(7))?;
            let failure = word_of(ORDERINGS, int("failure_ordering").unwrap_or(7))?;
            Some((|| {
                w.write_str("llvm.cmpxchg ")?;
                w.write_uses(module, &op.operands)?;
                write!(w, " {success} {failure}")?;
                w.write_extra_attrs(
                    ctx,
                    module,
                    op.attrs,
                    &["success_ordering", "failure_ordering"],
                    " ",
                )?;
                w.write_str(" : ")?;
                ty_of(w, ctx, module, op.operands[0].value)?;
                w.write_str(", ")?;
                ty_of(w, ctx, module, op.operands[1].value)
            })())
        }
        GLOBAL if op.sym_name.is_valid() => {
            let AttrValue::Type(ty, _) = attr(ctx, module, op, "global_type")? else {
                return None;
            };
            let linkage = match attr(ctx, module, op, "linkage") {
                Some(AttrValue::Str(s, _)) => module.get_string(*s).to_owned(),
                _ => "external".to_owned(),
            };
            Some((|| {
                write!(w, "llvm.mlir.global {linkage} ")?;
                if attr(ctx, module, op, "thread_local").is_some() {
                    w.write_str("thread_local ")?;
                }
                if attr(ctx, module, op, "constant").is_some() {
                    w.write_str("constant ")?;
                }
                w.write_symbol_ref(module, &[op.sym_name])?;
                w.write_str("(")?;
                if let Some(value) = attr(ctx, module, op, "value") {
                    w.write_attr_value(ctx, module, value, false)?;
                }
                w.write_str(")")?;
                w.write_extra_attrs(
                    ctx,
                    module,
                    op.attrs,
                    &["sym_name", "value", "global_type", "constant", "thread_local", "linkage"],
                    " ",
                )?;
                w.write_str(" : ")?;
                w.write_type(ctx, module, *ty)
            })())
        }
        ADDRESSOF if op.results.len() == 1 => {
            let value = attr(ctx, module, op, "global_name")?;
            Some((|| {
                w.write_str("llvm.mlir.addressof ")?;
                w.write_attr_value(ctx, module, value, false)?;
                w.write_str(" : ")?;
                ty_of(w, ctx, module, op.results[0].0)
            })())
        }
        _ => None,
    }
}

// MARK: Data

/// One relocation of a global: the address of `symbol`, plus `addend`, is stored at byte `offset` of its data (a pointer wide, little endian).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reloc {
    pub offset: usize,
    /// The name of a function or of another global (a path of a nested module is written with `::`).
    pub symbol: String,
    pub addend: i64,
}

/// The relocations of an `llvm.mlir.global` (`relocs = [{offset = 8 : i64, symbol = @f, addend = 0 : i64}]`), checked: each offset leaves room for a
/// pointer inside the data.
pub(crate) fn relocations(ctx: &Context, module: &Module, op: OpId) -> Result<Vec<Reloc>, String> {
    let data = module.op(op);
    let Some(AttrValue::List(items, _)) = attr(ctx, module, data, "relocs") else {
        return match attr(ctx, module, data, "relocs") {
            None => Ok(Vec::new()),
            Some(_) => Err("`relocs` is a list of `{offset = N : i64, symbol = @name}`".into()),
        };
    };
    let size = match attr(ctx, module, data, "global_type") {
        Some(AttrValue::Type(ty, _)) => crate::vm::memory::size_of(module, ctx, *ty)?,
        _ => return Err("a global needs a type".into()),
    };
    let pointer = module.target.pointer_width() as usize / 8;
    let mut out: Vec<Reloc> = Vec::new();
    for item in items {
        let AttrValue::Dict(entries, _) = item else {
            return Err("an entry of `relocs` is a `{offset = N : i64, symbol = @name}`".into());
        };
        let find = |key: &str| {
            let key = module.attr_key(key);
            entries.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v))
        };
        let offset = match find("offset").and_then(|v| int_of(ctx, module, v)) {
            Some(n) if n >= 0 => n as usize,
            _ => return Err("a relocation needs an `offset` that is an integer, not negative".into()),
        };
        let symbol = match find("symbol") {
            Some(AttrValue::SymbolRef(path, _)) => path.iter().map(|&id| module.get_ident(id)).collect::<Vec<_>>().join("::"),
            _ => return Err("a relocation needs a `symbol` (`@name`)".into()),
        };
        let addend = find("addend").and_then(|v| int_of(ctx, module, v)).unwrap_or(0) as i64;
        if offset.checked_add(pointer).is_none_or(|end| end > size) {
            return Err(format!("the relocation at byte {offset} does not fit in {size} bytes with a pointer of {pointer}"));
        }
        if out.iter().any(|r| r.offset < offset + pointer && offset < r.offset + pointer) {
            return Err(format!("two relocations overlap at byte {offset}"));
        }
        out.push(Reloc { offset, symbol, addend });
    }
    Ok(out)
}

/// The bytes an `llvm.mlir.global` holds: `value` laid out (little endian) up to the size of `global_type`, or zeros.
pub(crate) fn global_data(
    ctx: &Context,
    module: &Module,
    op: OpId,
) -> Result<crate::parser::ir::mlir::MlirData, String> {
    let data = module.op(op);
    let name = module.get_ident(data.sym_name).to_owned();
    let size = match attr(ctx, module, data, "global_type") {
        Some(AttrValue::Type(ty, _)) => crate::vm::memory::size_of(module, ctx, *ty)?,
        _ => return Err("a global needs a type".into()),
    };
    let constant = attr(ctx, module, data, "constant").is_some();
    let mut out = data_of(module, ctx, name, size, attr(ctx, module, data, "value"), constant)?;
    out.thread_local = attr(ctx, module, data, "thread_local").is_some();
    if let Some(a) = attr(ctx, module, data, "alignment").and_then(|v| super::vm::int_of(ctx, module, v))
        && let Ok(align) = usize::try_from(a)
        && align.is_power_of_two()
        && align > out.align
    {
        out.align = align;
    }
    out.relocs = relocations(ctx, module, op)?.into_iter().map(|r| (r.offset, r.symbol, r.addend)).collect();
    Ok(out)
}

/// The little-endian bytes of the integer a `dense<v>` splat of type `ty` repeats, and how many each element takes;
/// `None` unless the element is an integer of whole bytes, up to 128 bits.
fn splat_element(
    ctx: &Context,
    module: &Module,
    ty: crate::parser::ir::ids::TypeId,
    value: &AttrValue,
) -> Option<([u8; 16], usize)> {
    use crate::parser::ir::types::Type;
    let AttrValue::Int(id, _) = value else { return None };
    let element = match ctx.get_type(ty)? {
        Type::Tensor { elem, .. } | Type::Vector { elem, .. } => *elem,
        _ => return None,
    };
    let Type::Integer(bits) = ctx.get_type(element)? else { return None };
    (bits % 8 == 0 && (8..=128).contains(bits)).then_some(())?;
    Some((module.get_int(*id)?.to_le_bytes(), *bits as usize / 8))
}

/// The data of a global of `size` bytes: `value` laid out in the target's byte order, or zeros.
pub(crate) fn data_of(
    module: &Module,
    ctx: &Context,
    name: String,
    size: usize,
    value: Option<&AttrValue>,
    constant: bool,
) -> Result<crate::parser::ir::mlir::MlirData, String> {
    use crate::parser::ir::attr::DenseData;
    let mut bytes = vec![0u8; size];
    match value {
        None => {}
        Some(AttrValue::Dense {
            data: DenseData::Packed { bits, blob, .. },
            ..
        }) if bits % 8 == 0 => {
            let packed = ctx.get_blob(*blob).ok_or("a dense value with no data")?;
            if packed.len() > size {
                return Err(format!(
                    "{} bytes of initial value for a global of {size}",
                    packed.len()
                ));
            }
            bytes[..packed.len()].copy_from_slice(packed);
            // dense data is little endian (`ir::dense`); memory on a big endian target holds each element the other way round
            if !module.target.is_little_endian() && *bits > 8 {
                for element in bytes[..packed.len()].chunks_mut(*bits as usize / 8) {
                    element.reverse();
                }
            }
        }
        Some(AttrValue::Dense {
            data: DenseData::Splat(v),
            ..
        }) if matches!(&**v, AttrValue::Int(id, _) if module.get_int(*id) == Some(0)) => {}
        // one integer of whole bytes for every element (a string of one character, or of one repeated)
        Some(AttrValue::Dense {
            ty,
            data: DenseData::Splat(v),
            ..
        }) if splat_element(ctx, module, *ty, v).is_some() => {
            let (mut element, width) = splat_element(ctx, module, *ty, v).ok_or("a splat of no integer")?;
            if !module.target.is_little_endian() {
                element[..width].reverse();
            }
            for chunk in bytes.chunks_mut(width) {
                chunk.copy_from_slice(&element[..chunk.len()]);
            }
        }
        Some(_) => {
            return Err(
                "this initial value is not laid out yet (dense data of whole bytes, or a zero splat)"
                    .into(),
            );
        }
    }
    let align = if size >= 16 {
        16
    } else {
        size.next_power_of_two().max(1)
    };
    Ok(crate::parser::ir::mlir::MlirData {
        name,
        bytes,
        align,
        constant,
        thread_local: false,
        relocs: Vec::new(),
    })
}

// MARK: MLIR

/// The globals something of the module takes the address of (`llvm.mlir.addressof`), or names in the table of another: one that nothing uses is not told to LLVM, and
/// costs no module a copy of what it holds. One walk of the module for all of them: a walk each is the square of its size.
fn named_globals(ctx: &Context, module: &Module) -> ahash::AHashSet<String> {
    let joined = |path: &[dark_lang_common::value_store::IdentifierId]| path.iter().map(|&id| module.get_ident(id)).collect::<Vec<_>>().join("::");
    let symbol = module.attr_key("symbol");
    let mut named = ahash::AHashSet::new();
    for (_, o) in module.ops.iter() {
        let op = module.get_string(o.name);
        if op == ADDRESSOF
            && let Some(AttrValue::SymbolRef(path, _)) = attr(ctx, module, o, "global_name")
        {
            named.insert(joined(path));
        }
        // (the `relocs` of another global)
        if op == GLOBAL
            && let Some(AttrValue::List(items, _)) = attr(ctx, module, o, "relocs")
        {
            for i in items.iter() {
                let AttrValue::Dict(entries, _) = i else { continue };
                for (k, v) in entries.iter() {
                    if *k == symbol
                        && let Some(AttrValue::SymbolRef(path, _)) = ctx.get_attr(*v)
                    {
                        named.insert(joined(path));
                    }
                }
            }
        }
    }
    named
}

/// A constant of at most this many bytes is told to LLVM (a bigger one is only declared: the size of every module that uses it is what a lookup is worth).
const TOLD_LIMIT: usize = 1 << 20;

/// The ops that build the value of a constant global, for LLVM to see, and the type they build (the global's type as LLVM has it): its integers (up to 128 bits), floats
/// (`f16`, `bf16`, `f32`, `f64`, `f128`), `index` (an integer of the width of an address), arrays, structs (C layout; reordered ones in the order they are laid out; packed ones as
/// the integer they are), and pointers: the address of a function or a global of the module, as `relocs` says, with its addend, or a number, or null. The layout LLVM gives the type is
/// checked against ours field by field: where they differ, a load at a known offset would be folded to the wrong bytes. `None` for what this does not say (a union that holds an
/// address, a float with no LLVM type, more than [`INITIALIZER_OPS`] ops), which is declared as it was.
fn global_initializer(
    ctx: &Context,
    module: &Module,
    op: OpId,
    data: &crate::parser::ir::mlir::MlirData,
) -> Option<(crate::parser::ir::ids::TypeId, Vec<crate::parser::ir::mlir::MlirOp>)> {
    use crate::parser::ir::mlir::MlirEmit;
    let AttrValue::Type(ty, _) = attr(ctx, module, module.op(op), "global_type")? else {
        return None;
    };
    let mut b = InitBuilder { ctx, module, data, emit: MlirEmit::default(), width: module.target.pointer_width() as usize / 8 };
    let lowered = b.lowered(*ty)?;
    let value = b.value(*ty, 0)?;
    b.emit.op("llvm.return", &[value], &[], vec![]);
    Some((lowered, b.emit.ops))
}

/// The most ops an initializer is built of: a bigger constant than that is declared, and what is told of it is its bytes when it holds no address.
const INITIALIZER_OPS: usize = 16384;

struct InitBuilder<'a> {
    ctx: &'a Context,
    module: &'a Module,
    data: &'a crate::parser::ir::mlir::MlirData,
    emit: crate::parser::ir::mlir::MlirEmit,
    width: usize,
}

impl InitBuilder<'_> {
    fn bytes(&self, at: usize, n: usize) -> Option<&[u8]> {
        self.data.bytes.get(at..at.checked_add(n)?)
    }

    /// Whether an address is written somewhere in `at..at + n`.
    fn has_address(&self, at: usize, n: usize) -> bool {
        self.data.relocs.iter().any(|r| r.0 < at + n && at < r.0 + self.width)
    }

    /// The size and the alignment LLVM gives a type of `lowered` (the types that come out of [`Self::lowered`]).
    fn llvm_layout(&self, ty: crate::parser::ir::ids::TypeId) -> Option<(usize, usize)> {
        use crate::parser::ir::types::{Dim, FloatKind};
        // (a target may align its widest scalars below their size: SystemZ aligns `i128` and `f128` to 8)
        let cap = self.module.target.triple.arch.max_align() as usize;
        match self.ctx.get_type(ty.base())?.clone() {
            Type::Integer(n) if (1..=128).contains(&n) => {
                let size = (n as usize).div_ceil(8).next_power_of_two();
                Some((size, size.min(cap)))
            }
            Type::Float(FloatKind::F16 | FloatKind::BF16) => Some((2, 2)),
            Type::Float(FloatKind::F32) => Some((4, 4)),
            Type::Float(FloatKind::F64) => Some((8, 8)),
            Type::Float(FloatKind::F128) => Some((16, 16.min(cap))),
            Type::Ptr => Some((self.width, self.width)),
            Type::Array { elem, len: Dim::Fixed(n) } => {
                let (size, align) = self.llvm_layout(elem)?;
                Some((size.checked_mul(n as usize)?, align))
            }
            Type::Struct { fields, .. } => {
                let (mut at, mut align) = (0usize, 1usize);
                for f in &fields {
                    let (size, a) = self.llvm_layout(f.ty)?;
                    at = at.div_ceil(a) * a + size;
                    align = align.max(a);
                }
                Some((at.div_ceil(align) * align, align))
            }
            _ => None,
        }
    }

    /// The offset LLVM gives field `index` of the struct type `ty`.
    fn llvm_offset(&self, ty: crate::parser::ir::ids::TypeId, index: usize) -> Option<usize> {
        let Type::Struct { fields, .. } = self.ctx.get_type(ty.base())?.clone() else { return None };
        let mut at = 0usize;
        for (i, f) in fields.iter().enumerate() {
            let (size, a) = self.llvm_layout(f.ty)?;
            at = at.div_ceil(a) * a;
            if i == index {
                return Some(at);
            }
            at += size;
        }
        None
    }

    /// The order the fields of the struct `ty` are placed in, by position (`layout::physical_order_for`).
    fn order(&self, ty: crate::parser::ir::ids::TypeId) -> Option<Vec<usize>> {
        let Type::Struct { fields, layout } = self.ctx.get_type(ty.base())?.clone() else { return None };
        let types: Vec<_> = fields.iter().map(|f| f.ty).collect();
        Some(crate::parser::ir::layout::physical_order_for(crate::parser::ir::layout::Rules::of(&self.module.target), self.ctx, &types, layout))
    }

    /// The type that LLVM has for `ty`, with the layout we give it, or `None` when there is none or it differs.
    fn lowered(&self, ty: crate::parser::ir::ids::TypeId) -> Option<crate::parser::ir::ids::TypeId> {
        use crate::parser::ir::types::{Dim, FloatKind};
        let ours = crate::parser::ir::layout::layout_of(self.module, self.ctx, ty)?;
        let lowered = match self.ctx.get_type(ty.base())?.clone() {
            Type::Integer(n) if (1..=128).contains(&n) => ty,
            Type::Index => self.ctx.intern_type(Type::Integer(self.module.target.pointer_width())),
            Type::Float(FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64 | FloatKind::F128) | Type::Ptr => ty,
            Type::Array { elem, len: Dim::Fixed(n) } => self.ctx.intern_type(Type::Array { elem: self.lowered(elem)?, len: Dim::Fixed(n) }),
            Type::Struct { layout, .. } if layout.contains(StructLayout::PACKED) => {
                // the integer it is
                let bits = crate::parser::ir::layout::bit_size(self.module, self.ctx, ty)?;
                if !matches!(bits, 8 | 16 | 32 | 64 | 128) {
                    return None;
                }
                self.ctx.intern_type(Type::Integer(bits as u32))
            }
            Type::Struct { fields, .. } => {
                let mut placed = smallvec::SmallVec::new();
                for i in self.order(ty)? {
                    placed.push(crate::parser::ir::types::Field { name: fields[i].name, ty: self.lowered(fields[i].ty)? });
                }
                self.ctx.intern_type(Type::Struct { fields: placed, layout: StructLayout::empty() })
            }
            _ => return None,
        };
        let (size, _) = self.llvm_layout(lowered)?;
        if size as u64 != ours.size {
            return None;
        }
        // each field of a struct is where LLVM puts it
        if let Some(Type::Struct { layout, .. }) = self.ctx.get_type(ty.base()) {
            if !layout.contains(StructLayout::PACKED) {
                let ours = field_offsets_cached(self.module, self.ctx, ty)?;
                for (place, i) in self.order(ty)?.into_iter().enumerate() {
                    if self.llvm_offset(lowered, place)? as u64 != ours[i] {
                        return None;
                    }
                }
            }
        }
        Some(lowered)
    }

    /// An integer constant of up to 64 bits, or of 128 as two halves.
    fn integer(&mut self, ty: crate::parser::ir::ids::TypeId, bits: u32, at: usize) -> Option<crate::parser::ir::mlir::MlirValue> {
        let nbytes = (bits as usize).div_ceil(8).min(16);
        if self.has_address(at, nbytes) {
            return None;
        }
        let raw = self.bytes(at, nbytes)?;
        // the image is in the target's byte order (see `data_of`): as little endian bytes from here on
        let word = crate::vm::memory::get_uint(raw, self.module.target.is_little_endian()).to_le_bytes();
        let part = |this: &mut Self, bytes: [u8; 8], width: u32| {
            let wide = this.ctx.intern_type(Type::Integer(width));
            let unsigned = u64::from_le_bytes(bytes);
            let shift = 64 - width.min(64);
            let signed = ((unsigned << shift) as i64) >> shift;
            this.emit.op("llvm.mlir.constant", &[], &[wide], vec![("value", MlirAttr::Int(signed, Some(wide)))])[0]
        };
        if bits <= 64 {
            return Some(part(self, word[..8].try_into().ok()?, bits));
        }
        // wider: the low half and the high half, put together at the width
        let (lo, hi) = (part(self, word[..8].try_into().ok()?, 64), part(self, word[8..].try_into().ok()?, 64));
        let wide = ty;
        let lo = self.emit.op("llvm.zext", &[lo], &[wide], vec![])[0];
        let hi = self.emit.op("llvm.zext", &[hi], &[wide], vec![])[0];
        let sixty_four = self.emit.op("llvm.mlir.constant", &[], &[wide], vec![("value", MlirAttr::Int(64, Some(wide)))])[0];
        let high = self.emit.op("llvm.shl", &[hi, sixty_four], &[wide], vec![])[0];
        Some(self.emit.op("llvm.or", &[lo, high], &[wide], vec![])[0])
    }

    /// The value of type `ty` (an IR type) at byte `at` of the data, of the type [`Self::lowered`] says.
    fn value(&mut self, ty: crate::parser::ir::ids::TypeId, at: usize) -> Option<crate::parser::ir::mlir::MlirValue> {
        use crate::parser::ir::types::{Dim, FloatKind};
        if self.emit.ops.len() > INITIALIZER_OPS {
            return None;
        }
        let lowered = self.lowered(ty)?;
        match self.ctx.get_type(ty.base())?.clone() {
            Type::Integer(n) => self.integer(lowered, n, at),
            Type::Index => self.integer(lowered, self.module.target.pointer_width(), at),
            Type::Float(kind @ (FloatKind::F16 | FloatKind::BF16 | FloatKind::F32 | FloatKind::F64 | FloatKind::F128)) => {
                let bits = match kind {
                    FloatKind::F16 | FloatKind::BF16 => 16,
                    FloatKind::F32 => 32,
                    FloatKind::F64 => 64,
                    _ => 128,
                };
                let int = self.ctx.intern_type(Type::Integer(bits));
                let integer = self.integer(int, bits, at)?;
                Some(self.emit.op("llvm.bitcast", &[integer], &[ty], vec![])[0])
            }
            Type::Ptr => {
                let reloc = self.data.relocs.iter().find(|r| r.0 == at).cloned();
                let Some((_, symbol, addend)) = reloc else {
                    let word = self.bytes(at, self.width)?;
                    if word.iter().all(|&b| b == 0) {
                        return Some(self.emit.op("llvm.mlir.zero", &[], &[ty], vec![])[0]);
                    }
                    // a pointer that is a number
                    let int = self.ctx.intern_type(Type::Integer(self.width as u32 * 8));
                    let number = self.integer(int, self.width as u32 * 8, at)?;
                    return Some(self.emit.op("llvm.inttoptr", &[number], &[ty], vec![])[0]);
                };
                let module = self.module;
                let target = module.block_ops(module.module_block()).find(|&o| {
                    module.op(o).sym_name.is_valid() && module.get_ident(module.op(o).sym_name) == symbol.as_str()
                })?;
                let address = match module.get_string(module.op(target).name) {
                    "func.func" => {
                        let AttrValue::Type(function_type, _) = attr(self.ctx, module, module.op(target), "function_type")? else {
                            return None;
                        };
                        let f = self.emit.op("func.constant", &[], &[*function_type], vec![("value", MlirAttr::Symbol(symbol.clone()))])[0];
                        self.emit.op("builtin.unrealized_conversion_cast", &[f], &[ty], vec![])[0]
                    }
                    "llvm.mlir.global" => self.emit.op("llvm.mlir.addressof", &[], &[ty], vec![("global_name", MlirAttr::Symbol(symbol.clone()))])[0],
                    _ => return None,
                };
                if addend == 0 {
                    return Some(address);
                }
                // an address some bytes into the symbol
                let word = self.ctx.intern_type(Type::Integer(64));
                let byte = self.ctx.intern_type(Type::Integer(8));
                let offset = self.emit.op("llvm.mlir.constant", &[], &[word], vec![("value", MlirAttr::Int(addend, Some(word)))])[0];
                Some(self.emit.op(
                    "llvm.getelementptr",
                    &[address, offset],
                    &[ty],
                    vec![("elem_type", MlirAttr::Type(byte)), ("rawConstantIndices", MlirAttr::DenseI32(vec![i32::MIN]))],
                )[0])
            }
            Type::Array { elem, len: Dim::Fixed(n) } => {
                let size = crate::parser::ir::layout::layout_of(self.module, self.ctx, elem)?.size as usize;
                let elem_lowered = self.lowered(elem)?;
                // a long run of plain integers is one constant, not an op for each
                if n > 8 && !self.has_address(at, size * n as usize) {
                    if let Some(Type::Integer(bits @ (8 | 16 | 32 | 64))) = self.ctx.get_type(elem_lowered.base()).map(|t| (*t).clone()) {
                        let step = size;
                        let mut values = Vec::with_capacity(n as usize);
                        for i in 0..n as usize {
                            let raw = self.bytes(at + i * step, step)?;
                            let word = crate::vm::memory::get_uint(raw, self.module.target.is_little_endian()) as u64;
                            let shift = 64 - bits;
                            values.push(((word << shift) as i64) >> shift);
                        }
                        return Some(self.emit.op("llvm.mlir.constant", &[], &[lowered], vec![("value", MlirAttr::DenseInts(values, elem_lowered))])[0]);
                    }
                }
                let mut acc = self.emit.op("llvm.mlir.undef", &[], &[lowered], vec![])[0];
                for i in 0..n as usize {
                    let part = self.value(elem, at + i * size)?;
                    acc = self.emit.op("llvm.insertvalue", &[acc, part], &[lowered], vec![("position", MlirAttr::DenseI64(vec![i as i64]))])[0];
                }
                Some(acc)
            }
            // a packed struct is the integer its fields make
            Type::Struct { layout, .. } if layout.contains(StructLayout::PACKED) => {
                let Some(Type::Integer(bits)) = self.ctx.get_type(lowered.base()).map(|t| (*t).clone()) else { return None };
                self.integer(lowered, bits, at)
            }
            Type::Struct { fields, .. } => {
                let offsets = field_offsets_cached(self.module, self.ctx, ty)?;
                let mut acc = self.emit.op("llvm.mlir.undef", &[], &[lowered], vec![])[0];
                for (place, i) in self.order(ty)?.into_iter().enumerate() {
                    let part = self.value(fields[i].ty, at + *offsets.get(i)? as usize)?;
                    acc = self.emit.op("llvm.insertvalue", &[acc, part], &[lowered], vec![("position", MlirAttr::DenseI64(vec![place as i64]))])[0];
                }
                Some(acc)
            }
            _ => None,
        }
    }
}

fn own_attrs(ctx: &Context, module: &Module, op: OpId) -> Vec<(String, MlirAttr)> {
    crate::parser::passes::to_mlir::own_attrs(ctx, module, op).into_vec()
}

fn as_refs(attrs: &[(String, MlirAttr)]) -> Vec<(&str, MlirAttr)> {
    attrs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect()
}

/// An `index` becomes an integer as wide as an address; anything else is as it is.
fn wide(
    ctx: &Context,
    module: &Module,
    emit: &mut MlirEmit,
    value: crate::parser::ir::ids::ValueId,
) -> MlirValue {
    let ty = module.value(value).ty;
    if matches!(ctx.get_type(ty.base()), Some(Type::Index)) {
        let w = ctx.intern_type(Type::Integer(module.target.pointer_width()));
        emit.op("arith.index_cast", &[MlirValue::Ir(value)], &[w], vec![])[0]
    } else {
        MlirValue::Ir(value)
    }
}

/// What the ops of this file become for MLIR, when it is not themselves: `Ok(false)` for one that crosses as it is.
pub(super) fn mlir_convert(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut MlirEmit,
) -> Result<bool, String> {
    let name = module.get_string(module.op(op).name);
    let data = module.op(op);
    let own = own_attrs(ctx, module, op);
    match name {
        ALLOCA => {
            let count = wide(ctx, module, emit, data.operands[0].value);
            let ty = result_type(module, op, 0).ok_or("no result")?;
            let mut keep = own.clone();
            if let Some(AttrValue::Type(elem, _)) = attr(ctx, module, data, "elem_type") {
                let held = descriptor_of(ctx, module, *elem).or_else(|| {
                    matches!(ctx.get_type(elem.base()), Some(Type::Index))
                        .then(|| ctx.intern_type(Type::Integer(module.target.pointer_width())))
                });
                if let Some(held) = held {
                    keep.retain(|(k, _)| k != "elem_type");
                    keep.push(("elem_type".into(), MlirAttr::Type(held)));
                }
            }
            let made = emit.op(ALLOCA, &[count], &[ty], as_refs(&keep));
            emit.replace_with(&made);
            Ok(true)
        }
        GEP => {
            let Some(AttrValue::Type(elem, _)) = attr(ctx, module, data, "elem_type") else {
                return Err("no element type".into());
            };
            let elem = *elem;
            let elem_llvm = if let Some(descriptor) = descriptor_of(ctx, module, elem) {
                descriptor
            } else if matches!(ctx.get_type(elem.base()), Some(Type::Index)) {
                ctx.intern_type(Type::Integer(module.target.pointer_width()))
            } else {
                elem
            };
            let raw = attr(ctx, module, data, "rawConstantIndices")
                .and_then(|a| raw_indices(ctx, module, a))
                .ok_or("no indices")?;
            let ty = result_type(module, op, 0).ok_or("no result")?;
            let base = operands_of(module, op)[0];
            let dynamic: Vec<MlirValue> = data.operands[1..]
                .iter()
                .map(|u| wide(ctx, module, emit, u.value))
                .collect();
            let mut keep = own.clone();
            if raw.len() == 1 {
                // however the indices were written (a dense array, or a plain list of integers), MLIR wants a dense `i32` array
                keep.retain(|(k, _)| k != "rawConstantIndices" && k != "elem_type");
                keep.push(("elem_type".into(), MlirAttr::Type(elem_llvm)));
                keep.push((
                    "rawConstantIndices".into(),
                    MlirAttr::DenseI32(raw.iter().map(|r| r.map_or(i32::MIN, |n| n as i32)).collect()),
                ));
                let mut operands = vec![base];
                operands.extend(dynamic);
                let made = emit.op(GEP, &operands, &[ty], as_refs(&keep));
                emit.replace_with(&made);
                return Ok(true);
            }
            // several indices: the first steps over `elem`s, the rest go into it by the layout the VM uses, which is a byte offset to MLIR
            let rest: Vec<i64> = raw[1..]
                .iter()
                .map(|r| r.ok_or("an index into an aggregate that is not a constant"))
                .collect::<Result<_, _>>()?;
            let offset = super::vm::gep_offset(ctx, module, elem, &[0].into_iter().chain(rest).collect::<Vec<_>>())?;
            let byte = ctx.intern_type(Type::Integer(8));
            keep.retain(|(k, _)| k != "elem_type" && k != "rawConstantIndices");
            let mut at = base;
            if let Some(None) = raw.first() {
                let mut attrs = keep.clone();
                attrs.push(("elem_type".into(), MlirAttr::Type(elem_llvm)));
                attrs.push(("rawConstantIndices".into(), MlirAttr::DenseI32(vec![i32::MIN])));
                at = emit.op(GEP, &[at, dynamic[0]], &[ty], as_refs(&attrs))[0];
            } else if let Some(Some(n)) = raw.first() {
                let first = *n * crate::vm::memory::size_of(module, ctx, elem)? as i64;
                let mut attrs = keep.clone();
                attrs.push(("elem_type".into(), MlirAttr::Type(byte)));
                attrs.push(("rawConstantIndices".into(), MlirAttr::DenseI32(vec![first as i32])));
                at = emit.op(GEP, &[at], &[ty], as_refs(&attrs))[0];
            }
            let mut attrs = keep;
            attrs.push(("elem_type".into(), MlirAttr::Type(byte)));
            attrs.push(("rawConstantIndices".into(), MlirAttr::DenseI32(vec![offset as i32])));
            let made = emit.op(GEP, &[at], &[ty], as_refs(&attrs));
            emit.replace_with(&made);
            Ok(true)
        }
        // an `index` is not an integer for LLVM: it is an address-wide one
        "llvm.inttoptr" => {
            let from = wide(ctx, module, emit, data.operands[0].value);
            let ty = result_type(module, op, 0).ok_or("no result")?;
            let made = emit.op("llvm.inttoptr", &[from], &[ty], as_refs(&own));
            emit.replace_with(&made);
            Ok(true)
        }
        "llvm.ptrtoint" => {
            let ty = result_type(module, op, 0).ok_or("no result")?;
            if matches!(ctx.get_type(ty.base()), Some(Type::Index)) {
                let w = ctx.intern_type(Type::Integer(module.target.pointer_width()));
                let operands = operands_of(module, op);
                let int = emit.op("llvm.ptrtoint", &operands, &[w], as_refs(&own));
                let made = emit.op("arith.index_cast", &int, &[ty], vec![]);
                emit.replace_with(&made);
                Ok(true)
            } else {
                Ok(false)
            }
        }
        "llvm.load" => {
            let ty = result_type(module, op, 0).ok_or("no result")?;
            // a memref in memory reached through a raw pointer is its descriptor
            if let Some(descriptor) = descriptor_of(ctx, module, ty) {
                let mut attrs = crate::parser::passes::to_mlir::own_attrs(ctx, module, op);
                super::normalize_op_attrs(ctx, module, op, &mut attrs)?;
                let norm = attrs.into_vec();
                let operands = operands_of(module, op);
                let loaded = emit.op("llvm.load", &operands, &[descriptor], as_refs(&norm));
                let made = emit.op("builtin.unrealized_conversion_cast", &loaded, &[ty], vec![]);
                emit.replace_with(&made);
                Ok(true)
            } else if matches!(ctx.get_type(ty.base()), Some(Type::Index)) {
                let mut attrs = crate::parser::passes::to_mlir::own_attrs(ctx, module, op);
                super::normalize_op_attrs(ctx, module, op, &mut attrs)?;
                let norm = attrs.into_vec();
                let w = ctx.intern_type(Type::Integer(module.target.pointer_width()));
                let operands = operands_of(module, op);
                let loaded = emit.op("llvm.load", &operands, &[w], as_refs(&norm));
                let made = emit.op("arith.index_cast", &loaded, &[ty], vec![]);
                emit.replace_with(&made);
                Ok(true)
            } else {
                Ok(false)
            }
        }
        "llvm.store" => {
            let val_id = data.operands.first().ok_or("no value")?.value;
            if let Some(descriptor) = descriptor_of(ctx, module, module.value(val_id).ty) {
                let mut attrs = crate::parser::passes::to_mlir::own_attrs(ctx, module, op);
                super::normalize_op_attrs(ctx, module, op, &mut attrs)?;
                let norm = attrs.into_vec();
                let val = emit.op("builtin.unrealized_conversion_cast", &[MlirValue::Ir(val_id)], &[descriptor], vec![])[0];
                let mut operands = vec![val];
                operands.extend(data.operands[1..].iter().map(|u| MlirValue::Ir(u.value)));
                emit.op("llvm.store", &operands, &[], as_refs(&norm));
                emit.replace_with(&[]);
                Ok(true)
            } else if matches!(ctx.get_type(module.value(val_id).ty.base()), Some(Type::Index)) {
                let mut attrs = crate::parser::passes::to_mlir::own_attrs(ctx, module, op);
                super::normalize_op_attrs(ctx, module, op, &mut attrs)?;
                let norm = attrs.into_vec();
                let val = wide(ctx, module, emit, val_id);
                let mut operands = vec![val];
                operands.extend(data.operands[1..].iter().map(|u| MlirValue::Ir(u.value)));
                emit.op("llvm.store", &operands, &[], as_refs(&norm));
                emit.replace_with(&[]);
                Ok(true)
            } else {
                Ok(false)
            }
        }
        EXTRACT => {
            let ty = result_type(module, op, 0).ok_or("no result")?;
            if matches!(ctx.get_type(ty.base()), Some(Type::Index)) {
                let w = ctx.intern_type(Type::Integer(module.target.pointer_width()));
                let operands = operands_of(module, op);
                let extracted = emit.op(EXTRACT, &operands, &[w], as_refs(&own));
                let made = emit.op("arith.index_cast", &extracted, &[ty], vec![]);
                emit.replace_with(&made);
                Ok(true)
            } else {
                Ok(false)
            }
        }
        INSERT => {
            let val_id = data.operands.get(1).ok_or("no value")?.value;
            if matches!(ctx.get_type(module.value(val_id).ty.base()), Some(Type::Index)) {
                let ty = result_type(module, op, 0).ok_or("no result")?;
                let container = MlirValue::Ir(data.operands[0].value);
                let val = wide(ctx, module, emit, val_id);
                let made = emit.op(INSERT, &[container, val], &[ty], as_refs(&own));
                emit.replace_with(&made);
                Ok(true)
            } else {
                Ok(false)
            }
        }
        _ if name.starts_with("llvm.intr.") || name == "llvm.icmp" => {
            let is_idx = |ty: TypeId| matches!(ctx.get_type(ty.base()), Some(Type::Index));
            let has_idx_op = data.operands.iter().any(|u| is_idx(module.value(u.value).ty));
            let has_idx_res = data.results.iter().any(|&(v, _)| is_idx(module.value(v).ty));
            if !has_idx_op && !has_idx_res {
                return Ok(false);
            }
            let mut attrs = crate::parser::passes::to_mlir::own_attrs(ctx, module, op);
            super::normalize_op_attrs(ctx, module, op, &mut attrs)?;
            let norm = attrs.into_vec();
            let w = ctx.intern_type(Type::Integer(module.target.pointer_width()));
            let ops: Vec<MlirValue> = data.operands.iter().map(|u| wide(ctx, module, emit, u.value)).collect();
            let res_tys: Vec<TypeId> = data
                .results
                .iter()
                .map(|&(v, _)| {
                    let t = module.value(v).ty;
                    if is_idx(t) { w } else { t }
                })
                .collect();
            let raw = emit.op(name, &ops, &res_tys, as_refs(&norm));
            let final_res: Vec<MlirValue> = raw
                .into_iter()
                .zip(data.results.iter())
                .map(|(rv, &(v, _))| {
                    let orig = module.value(v).ty;
                    if is_idx(orig) {
                        emit.op("arith.index_cast", &[rv], &[orig], vec![])[0]
                    } else {
                        rv
                    }
                })
                .collect();
            emit.replace_with(&final_res);
            Ok(true)
        }
        GLOBAL => {
            // the bytes live in the shared runtime (one copy, one address); the module only declares the symbol...
            let data = global_data(ctx, module, op)?;
            // ...and says what a constant holds, when it can, so that LLVM reads it: a load from the table with a known index is the function it names, and the
            // call through it is a call of that function (devirtualized, inlined). `available_externally` is a definition that is not emitted: the address is the runtime's
            if data.constant && !data.thread_local {
                if let Some((array, body)) = global_initializer(ctx, module, op, &data).filter(|_| !data.relocs.is_empty() && emit.named.get_or_init(|| named_globals(ctx, module)).contains(&data.name)) {
                    let attrs = vec![
                        ("sym_name", MlirAttr::Str(data.name.clone())),
                        ("global_type", MlirAttr::Type(array)),
                        ("linkage", MlirAttr::AvailableExternallyLinkage),
                        ("constant", MlirAttr::Unit),
                    ];
                    emit.data.push(data);
                    emit.declare_with_body(GLOBAL, attrs, body);
                    return Ok(true);
                }
            }
            let byte = ctx.intern_type(Type::Integer(8));
            // a constant table of plain data is told too (its bytes), so a load of an element at a known index is a number to LLVM, and a `switch`-like lookup folds
            if data.constant && !data.thread_local && data.relocs.is_empty() && !data.bytes.is_empty() && data.bytes.len() <= TOLD_LIMIT && emit.named.get_or_init(|| named_globals(ctx, module)).contains(&data.name) {
                let bytes = ctx.intern_type(Type::Array { elem: byte, len: crate::parser::ir::types::Dim::Fixed(data.bytes.len() as u64) });
                let attrs = vec![
                    ("sym_name", MlirAttr::Str(data.name.clone())),
                    ("global_type", MlirAttr::Type(bytes)),
                    ("linkage", MlirAttr::AvailableExternallyLinkage),
                    ("constant", MlirAttr::Unit),
                    ("value", MlirAttr::DenseInts(data.bytes.iter().map(|&b| i64::from(b as i8)).collect(), byte)),
                ];
                emit.data.push(data);
                emit.declare(GLOBAL, &[], attrs, 1);
                return Ok(true);
            }
            let mut attrs = vec![
                ("sym_name", MlirAttr::Str(data.name.clone())),
                ("global_type", MlirAttr::Type(byte)),
                ("linkage", MlirAttr::ExternalLinkage),
            ];
            if data.constant {
                attrs.push(("constant", MlirAttr::Unit));
            }
            if data.thread_local {
                attrs.push(("thread_local_", MlirAttr::Unit));
            }
            emit.data.push(data);
            emit.declare(GLOBAL, &[], attrs, 1);
            Ok(true)
        }
        _ => Ok(false),
    }
}

// MARK: Checks

/// The ops that read or write memory at an address: each may say how that address is aligned.
pub(super) const ACCESSES: &[&str] = &["llvm.load", "llvm.store", RMW, CAS];

/// `{alignment = N}`: a power of two; an atomic access is aligned at least as the type is.
pub(super) fn alignment(
    env: &crate::parser::verify::TypeEnv<'_>,
    op: OpId,
    out: &mut Vec<crate::parser::verify::Finding>,
) {
    use dark_lang_diagnostics::errors::diganostic_error::BadAlignment;
    let module = env.module;
    let data = module.op(op);
    let name = module.get_string(data.name);
    let Some(attr) = attr(env.ctx, module, data, "alignment") else {
        return;
    };
    let given = int_of(env.ctx, module, attr).and_then(|n| u64::try_from(n).ok());
    let mut push = |why: &str| {
        out.push(crate::parser::verify::Finding {
            op,
            diag: BadAlignment::diag(name, why),
        })
    };
    let Some(n) = given.filter(|n| n.is_power_of_two()) else {
        push("a power of two, at least 1");
        return;
    };
    let accessed = match name {
        "llvm.store" => data.operands.first().map(|u| env.ty(u.value)),
        RMW | CAS => data.operands.get(1).map(|u| env.ty(u.value)),
        _ => data.results.first().map(|(v, _)| env.ty(*v)),
    };
    let natural = accessed
        .and_then(|t| crate::parser::ir::layout::layout_of(module, env.ctx, t))
        .map(|l| l.align);
    if matches!(name, RMW | CAS) && natural.is_some_and(|a| n < a) {
        push("an atomic access is aligned at least as its type is");
    }
}
