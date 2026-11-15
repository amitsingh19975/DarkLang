//! `smt` with a solver: the ops of MLIR's `smt` dialect read as MLIR's page for them says (<https://mlir.llvm.org/docs/Dialects/SMT/>), the generic form
//! too.
//!
//! ```text
//! %r = smt.solver (%in) : (i32) -> i32 {
//!   %x = smt.declare_fun "x" : !smt.bv<8>
//!   %c = smt.bv.constant #smt.bv<3> : !smt.bv<8>
//!   %lt = smt.bv.cmp ult %x, %c : !smt.bv<8>
//!   smt.assert %lt
//!   %v = smt.check sat { %one = arith.constant 1 : i32  smt.yield %one : i32 }
//!               unknown { %m = arith.constant 0 : i32  smt.yield %m : i32 }
//!               unsat { %z = arith.constant -1 : i32  smt.yield %z : i32 } -> i32
//!   smt.yield %v : i32
//! }
//! ```
//!
//! What an `smt.solver` computes does not depend on any value that is known only when the program runs: the SMT terms are built from constants and
//! declarations, and the concrete values only come in and go out (the inputs and results of the solver, what the `smt.check` regions yield). So it is
//! decided when the program is lowered: the solver reads the terms of its body in order (the assertions with `push`/`pop`/`reset`), asks the decision
//! procedure of [`super::smt_solver`] at each `smt.check`, and the op becomes the concrete ops of the solver body, with each check replaced by the ops of the
//! region the answer chooses. What is left is `arith` (and whatever else the concrete ops were), so the VM and the JIT run it alike.
//!
//! The body of a solver is straight-line (one block; a concrete op that has regions of its own may sit in it, but not one that holds SMT ops): a solver in
//! a loop or under a branch of the solver's own is not lowered (`E161`). An SMT op outside any solver is the same. What the procedure decides, and when it
//! answers `unknown`, is in [`super::smt_solver`].

use std::collections::HashMap;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue,
            context::Context,
            flags::OpFlags,
            ids::{AttrId, OpId, TypeId, ValueId},
            loc::TokenSpanIndex,
            module::Module,
            types::Type,
        },
        rewrite::{PatternSet, Rewriter},
    },
};

use super::{
    Hooks,
    smt_solver::{BvBin, Node, Sort, Store, T, Verdict},
};

pub(super) fn hooks() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("arith", patterns)), exec: None, lowered: lowered(), types: None }
}

/// Every op of the dialect: each is gone after the lowering.
fn lowered() -> &'static [&'static str] {
    static NAMES: std::sync::OnceLock<&'static [&'static str]> = std::sync::OnceLock::new();
    NAMES.get_or_init(|| {
        let names: Vec<&'static str> = super::data::SMT.iter().map(|row| row.split('|').next().unwrap_or_default()).collect();
        Box::leak(names.into_boxed_slice())
    })
}

// ---- syntax ----

/// The body of `!smt.func<(!smt.int, !smt.bool) !smt.bool>` and `!smt.array<[!smt.int -> !smt.bool]>`: a list node of the domain types and the range.
pub(super) fn parse_type(p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        "smt.func" => {
            let m = p.start();
            p.expect(LAngle);
            let dom = p.start();
            if p.expect(LParen) {
                p.delimited(RParen, Some(Comma), |p| {
                    p.ty();
                });
            }
            dom.complete(p, NodeKind::AttrList);
            // the range follows the domain, with or without an arrow
            p.eat(Arrow);
            p.ty();
            p.expect(RAngle);
            m.complete(p, NodeKind::AttrDialect);
        }
        "smt.array" => {
            let m = p.start();
            p.expect(LAngle);
            p.expect(LBracket);
            p.ty();
            p.expect(Arrow);
            p.ty();
            p.expect(RBracket);
            p.expect(RAngle);
            m.complete(p, NodeKind::AttrDialect);
        }
        _ => return CstParserResult::Skip,
    }
    CstParserResult::Success
}

/// A word that is a keyword of the syntax (a predicate, `signed`): a node of its own so that the converter finds it.
fn word(p: &mut Parser) {
    let m = p.start();
    p.bump_any();
    m.complete(p, NodeKind::Name);
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        "smt.constant" | "smt.int.constant" | "smt.push" | "smt.pop" | "smt.set_logic" => {
            p.attr_value_untyped();
            p.opt_attr_dict();
        }
        "smt.bv.constant" => {
            p.attr_value_untyped();
            p.colon_type();
            p.opt_attr_dict();
        }
        "smt.declare_fun" => {
            if p.at(StringLiteral) {
                p.attr_value_untyped();
            }
            p.opt_attr_dict();
            p.colon_type();
        }
        "smt.reset" => {
            p.opt_attr_dict();
        }
        "smt.and" | "smt.or" | "smt.xor" | "smt.not" | "smt.implies" | "smt.assert" | "smt.int.add" | "smt.int.sub" | "smt.int.mul" | "smt.int.div"
        | "smt.int.mod" | "smt.int.abs" => {
            p.operands();
            p.opt_attr_dict();
        }
        "smt.eq" | "smt.distinct" | "smt.bv.concat" => {
            p.operands();
            p.opt_attr_dict();
            if p.at(Colon) {
                p.colon_types();
            }
        }
        "smt.bv.add" | "smt.bv.and" | "smt.bv.ashr" | "smt.bv.lshr" | "smt.bv.mul" | "smt.bv.or" | "smt.bv.sdiv" | "smt.bv.shl" | "smt.bv.smod"
        | "smt.bv.srem" | "smt.bv.udiv" | "smt.bv.urem" | "smt.bv.xor" | "smt.bv.neg" | "smt.bv.not" | "smt.ite" | "smt.int2bv" => {
            p.operands();
            p.opt_attr_dict();
            p.colon_type();
        }
        "smt.bv.cmp" => {
            if p.at(Identifier) {
                word(p);
            }
            p.operands();
            p.opt_attr_dict();
            p.colon_type();
        }
        "smt.int.cmp" => {
            if p.at(Identifier) {
                word(p);
            }
            p.operands();
            p.opt_attr_dict();
        }
        "smt.bv2int" => {
            p.value_use();
            if p.at(Identifier) && p.cur_text() == "signed" {
                word(p);
            }
            p.opt_attr_dict();
            p.colon_type();
        }
        "smt.bv.extract" => {
            p.value_use();
            p.expect_kw("from");
            p.attr_value_untyped();
            p.opt_attr_dict();
            p.colon_type();
        }
        "smt.bv.repeat" => {
            p.attr_value_untyped();
            p.expect_kw("times");
            p.value_use();
            p.opt_attr_dict();
            p.colon_type();
        }
        "smt.array.select" => {
            p.value_use();
            p.expect(LBracket);
            p.value_use();
            p.expect(RBracket);
            p.opt_attr_dict();
            p.colon_type();
        }
        "smt.array.store" => {
            p.value_use();
            p.expect(LBracket);
            p.value_use();
            p.expect(RBracket);
            p.expect(Comma);
            p.value_use();
            p.opt_attr_dict();
            p.colon_type();
        }
        "smt.array.broadcast" => {
            p.value_use();
            p.opt_attr_dict();
            p.colon_type();
        }
        "smt.apply_func" => {
            p.value_use();
            p.operands_in(LParen, RParen);
            p.opt_attr_dict();
            p.colon_type();
        }
        "smt.yield" => {
            if !p.at(RBrace) && !p.at(Caret) && !p.at_eof() && !p.at(Colon) {
                p.operands();
                if p.at(Colon) {
                    p.colon_types();
                }
            }
            p.opt_attr_dict();
        }
        "smt.check" => {
            p.opt_attr_dict();
            p.expect_kw("sat");
            p.region();
            p.expect_kw("unknown");
            p.region();
            p.expect_kw("unsat");
            p.region();
            if p.eat(Arrow) {
                let m = p.start();
                if p.at(LParen) {
                    p.bump(LParen);
                    p.delimited(RParen, Some(Comma), |p| {
                        p.ty();
                    });
                } else {
                    p.ty();
                }
                m.complete(p, NodeKind::Field);
            }
        }
        "smt.solver" => {
            p.operands_in(LParen, RParen);
            p.opt_attr_dict();
            p.colon_type();
            p.region();
        }
        "smt.exists" | "smt.forall" => {
            if p.at(LBracket) {
                p.attr_value_untyped();
            }
            p.opt_keyword("no_pattern");
            if p.opt_keyword("weight") {
                p.attr_value_untyped();
            }
            p.opt_attributes();
            p.region();
            if p.opt_keyword("patterns") {
                p.region();
            }
        }
        _ => return CstParserResult::Skip,
    }
    CstParserResult::Success
}

fn is_type_node(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType)
}

/// A type of the dialect that has no parameters worth keeping (the sort of the result of an op that does not write it).
fn opaque(cx: &OpConv<'_, '_>, text: &str) -> TypeId {
    cx.intern_type(Type::Opaque { dialect: cx.string_id("smt"), text: cx.string_id(text) })
}

enum Result {
    Bool,
    Int,
    /// The type the op ends in (`: T`).
    Written,
    /// What the type that is written does not say.
    Other(&'static str),
    Nothing,
}

fn result_of(name: &str) -> Result {
    match name {
        "smt.constant" | "smt.and" | "smt.or" | "smt.xor" | "smt.not" | "smt.implies" | "smt.eq" | "smt.distinct" | "smt.bv.cmp" | "smt.int.cmp"
        | "smt.exists" | "smt.forall" => Result::Bool,
        "smt.int.constant" | "smt.int.add" | "smt.int.sub" | "smt.int.mul" | "smt.int.div" | "smt.int.mod" | "smt.int.abs" | "smt.bv2int" => Result::Int,
        "smt.bv.concat" | "smt.bv.repeat" => Result::Other("bv"),
        "smt.array.select" | "smt.apply_func" => Result::Other("value"),
        "smt.assert" | "smt.push" | "smt.pop" | "smt.reset" | "smt.set_logic" | "smt.yield" => Result::Nothing,
        _ => Result::Written,
    }
}

fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    if !lowered().contains(&name) {
        return ConvertResult::Skip;
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    let nodes = cx.nodes();
    // operands, in the order written: a lone value, or a list of them
    let mut uses = Vec::new();
    for &n in &nodes {
        match cx.kind(n) {
            NodeKind::ValueUse => uses.push(n),
            NodeKind::OperandList => uses.extend(cx.children(n).into_iter().filter(|&c| cx.kind(c) == NodeKind::ValueUse)),
            _ => {}
        }
    }
    for u in uses {
        cx.operand(u, None);
    }
    // the words of the syntax: the predicate of a comparison, `signed`
    let words: Vec<String> = nodes.iter().filter(|&&n| cx.kind(n) == NodeKind::Name).skip(1).map(|&n| cx.name_text(n)).collect();
    match name {
        "smt.bv.cmp" | "smt.int.cmp" => {
            if let Some(w) = words.first() {
                let a = cx.str_attr(w);
                cx.set_attr("pred", a);
            }
        }
        "smt.bv2int" if words.iter().any(|w| w == "signed") => {
            let a = cx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
            cx.set_attr("is_signed", a);
        }
        _ => {}
    }
    // the number or word an op carries
    if let Some(node) = cx.find(NodeKind::AttrValue) {
        let key = match name {
            "smt.constant" | "smt.int.constant" | "smt.bv.constant" => Some("value"),
            "smt.push" | "smt.pop" => Some("count"),
            "smt.set_logic" => Some("logic"),
            "smt.declare_fun" => Some("namePrefix"),
            "smt.bv.extract" => Some("lowBit"),
            "smt.bv.repeat" => Some("count"),
            _ => None,
        };
        if let Some(key) = key {
            let mut value = cx.attr(node);
            // `#smt.bv<5>`: keep the number
            if name == "smt.bv.constant"
                && let Some(AttrValue::Dialect { body, .. }) = cx.ctx().get_attr(value).cloned()
                && let Some(AttrValue::List(items, _)) = cx.ctx().get_attr(body).cloned()
                && let Some(first) = items.into_iter().next()
            {
                value = cx.intern_attr(first);
            }
            cx.set_attr(key, value);
        }
    }
    // regions: the bodies are in order (check: sat, unknown, unsat)
    for node in nodes.iter().copied().filter(|&n| cx.kind(n) == NodeKind::Region).collect::<Vec<_>>() {
        let r = cx.region(node);
        cx.ensure_terminator(r, "smt.yield");
    }
    // the types written: after the arrow (check) or after the colon
    let mut after_arrow: Vec<TypeId> = Vec::new();
    for &n in &nodes {
        if cx.kind(n) == NodeKind::Field {
            for c in cx.children(n) {
                if cx.kind(c) == NodeKind::ExprList {
                    after_arrow.extend(cx.types(c));
                } else if is_type_node(cx.kind(c)) {
                    after_arrow.push(cx.ty(c));
                }
            }
        }
    }
    let written: Vec<TypeId> = if name == "smt.check" || name == "smt.yield" { Vec::new() } else { cx.colon_types() };
    match name {
        "smt.check" => cx.results(&after_arrow),
        "smt.solver" => {
            let outs = match written.first().and_then(|&t| cx.type_of(t)) {
                Some(Type::Func(sig)) => sig.outputs.to_vec(),
                _ => Vec::new(),
            };
            cx.results(&outs);
        }
        _ => match result_of(name) {
            Result::Bool => {
                let t = opaque(cx, "bool");
                cx.results(&[t]);
            }
            Result::Int => {
                let t = opaque(cx, "int");
                cx.results(&[t]);
            }
            Result::Other(text) => {
                let t = opaque(cx, text);
                cx.results(&[t]);
            }
            Result::Nothing => cx.results(&[]),
            Result::Written => {
                // `bv.extract` writes `(in) -> out`
                let t = match written.last().copied() {
                    Some(t) => match cx.type_of(t) {
                        Some(Type::Func(sig)) => sig.outputs.first().copied().unwrap_or(t),
                        _ => t,
                    },
                    None => opaque(cx, "value"),
                };
                cx.results(&[t]);
            }
        },
    }
    if name == "smt.yield" {
        cx.add_flags(OpFlags::TERMINATOR);
    }
    ConvertResult::Success
}

// ---- sorts of types ----

enum Decl {
    Sort(Sort),
    Func(Vec<Sort>, Sort),
}

fn int_of(module: &Module, value: &AttrValue, ctx: &Context) -> Option<i128> {
    match value {
        AttrValue::Int(id, _) => module.get_int(*id),
        AttrValue::Typed { value, .. } => int_of(module, ctx.get_attr(*value)?, ctx),
        _ => None,
    }
}

fn decl_of(ctx: &Context, module: &Module, ty: TypeId) -> Option<Decl> {
    let Some(Type::Dialect { kind, payload, .. }) = ctx.get_type(ty).cloned() else { return None };
    let body = if payload.is_valid() { ctx.get_attr(AttrId::new(payload.to_i32s().0)).cloned() } else { None };
    let sort = |t: &AttrValue| match t {
        AttrValue::Type(t, _) => match decl_of(ctx, module, *t) {
            Some(Decl::Sort(s)) => Some(s),
            _ => None,
        },
        _ => None,
    };
    match (module.get_string(kind), body) {
        ("smt.bool", _) => Some(Decl::Sort(Sort::Bool)),
        ("smt.int", _) => Some(Decl::Sort(Sort::Int)),
        ("smt.bv", Some(AttrValue::List(items, _))) => {
            let w = int_of(module, items.first()?, ctx)?;
            (1..=4096).contains(&w).then(|| Decl::Sort(Sort::Bv(w as u32)))
        }
        ("smt.array", Some(AttrValue::List(items, _))) => {
            Some(Decl::Sort(Sort::Array(Box::new(sort(items.first()?)?), Box::new(sort(items.get(1)?)?))))
        }
        ("smt.func", Some(AttrValue::List(items, _))) => {
            let AttrValue::List(dom, _) = items.first()? else { return None };
            let dom: Option<Vec<Sort>> = dom.iter().map(sort).collect();
            Some(Decl::Func(dom?, sort(items.get(1)?)?))
        }
        _ => None,
    }
}

// ---- the lowering ----

/// What the walk of a solver found, to be done to the IR once it is known the whole body is understood.
struct Plan {
    /// Concrete ops to hoist out of the solver, in order.
    moves: Vec<OpId>,
    /// (value, what replaces it): block arguments by the inputs, the results of a check by what its region yielded.
    subst: Vec<(ValueId, ValueId)>,
    results: Vec<ValueId>,
}

struct Walk<'a> {
    ctx: &'a Context,
    module: &'a Module,
    rw_m: crate::parser::rewrite::Matchers<'a>,
    store: Store,
    terms: HashMap<ValueId, T>,
    funcs: HashMap<ValueId, u32>,
    assertions: Vec<T>,
    marks: Vec<usize>,
    plan: Plan,
    /// What each value was replaced by so far.
    resolved: HashMap<ValueId, ValueId>,
}

fn name_of(module: &Module, op: OpId) -> &str {
    module.get_string(module.op(op).name)
}

fn holds_smt(module: &Module, op: OpId) -> bool {
    module.op(op).regions.iter().any(|&r| {
        module.region(r).blocks.iter().any(|&b| module.block_ops(b).any(|o| name_of(module, o).starts_with("smt.") || holds_smt(module, o)))
    })
}

impl<'a> Walk<'a> {
    fn resolve(&self, mut v: ValueId) -> ValueId {
        while let Some(&n) = self.resolved.get(&v) {
            v = n;
        }
        v
    }

    fn term(&mut self, v: ValueId) -> T {
        match self.terms.get(&v) {
            Some(&t) => t,
            None => self.store.add(Node::Unsupported),
        }
    }

    fn args(&mut self, op: OpId) -> Vec<T> {
        let values: Vec<ValueId> = self.module.op(op).operands.iter().map(|u| u.value).collect();
        values.into_iter().map(|v| self.term(v)).collect()
    }

    fn result(&self, op: OpId) -> Option<ValueId> {
        self.module.op(op).results.first().map(|&(v, _)| v)
    }

    fn result_sort(&self, op: OpId) -> Option<Decl> {
        decl_of(self.ctx, self.module, self.module.value(self.result(op)?).ty)
    }

    fn pred(&self, op: OpId, names: &[&str]) -> Option<u8> {
        match self.rw_m.attr(op, "pred")? {
            AttrValue::Str(id, _) => names.iter().position(|n| *n == self.module.get_string(*id)).map(|i| i as u8),
            AttrValue::Id(id, _) => names.iter().position(|n| *n == self.module.get_ident(*id)).map(|i| i as u8),
            _ => None,
        }
    }

    /// The term an op of the theory makes, if it makes one.
    fn build(&mut self, op: OpId) -> Option<Node> {
        let name = name_of(self.module, op).to_owned();
        let a = self.args(op);
        let un = Node::Unsupported;
        let at = |i: usize| a.get(i).copied();
        Some(match name.as_str() {
            "smt.constant" => match self.rw_m.attr(op, "value") {
                Some(AttrValue::Bool(b, _)) => Node::BoolC(*b),
                _ => un,
            },
            "smt.int.constant" => match self.rw_m.int_attr(op, "value").and_then(|i| i.to_i128()) {
                Some(c) => Node::IntC(c),
                None => un,
            },
            "smt.bv.constant" => match (self.result_sort(op), self.rw_m.int_attr(op, "value").and_then(|i| i.to_u128())) {
                (Some(Decl::Sort(Sort::Bv(w))), Some(v)) if w <= 128 => Node::BvC(w, if w == 128 { v } else { v & ((1u128 << w) - 1) }),
                _ => un,
            },
            "smt.and" => Node::And(a),
            "smt.or" => Node::Or(a),
            "smt.xor" => Node::Xor(a),
            "smt.not" => Node::Not(at(0)?),
            "smt.implies" => Node::Implies(at(0)?, at(1)?),
            "smt.eq" => Node::Eq(a),
            "smt.distinct" => Node::Distinct(a),
            "smt.ite" => Node::Ite(at(0)?, at(1)?, at(2)?),
            "smt.bv.add" => Node::Bv(BvBin::Add, at(0)?, at(1)?),
            "smt.bv.mul" => Node::Bv(BvBin::Mul, at(0)?, at(1)?),
            "smt.bv.and" => Node::Bv(BvBin::And, at(0)?, at(1)?),
            "smt.bv.or" => Node::Bv(BvBin::Or, at(0)?, at(1)?),
            "smt.bv.xor" => Node::Bv(BvBin::Xor, at(0)?, at(1)?),
            "smt.bv.shl" => Node::Bv(BvBin::Shl, at(0)?, at(1)?),
            "smt.bv.lshr" => Node::Bv(BvBin::Lshr, at(0)?, at(1)?),
            "smt.bv.ashr" => Node::Bv(BvBin::Ashr, at(0)?, at(1)?),
            "smt.bv.udiv" => Node::Bv(BvBin::Udiv, at(0)?, at(1)?),
            "smt.bv.urem" => Node::Bv(BvBin::Urem, at(0)?, at(1)?),
            "smt.bv.sdiv" => Node::Bv(BvBin::Sdiv, at(0)?, at(1)?),
            "smt.bv.srem" => Node::Bv(BvBin::Srem, at(0)?, at(1)?),
            "smt.bv.smod" => Node::Bv(BvBin::Smod, at(0)?, at(1)?),
            "smt.bv.concat" => Node::Bv(BvBin::Concat, at(0)?, at(1)?),
            "smt.bv.neg" => Node::BvNeg(at(0)?),
            "smt.bv.not" => Node::BvNot(at(0)?),
            "smt.bv.extract" => match (self.result_sort(op), self.rw_m.int_attr(op, "lowBit").and_then(|i| i.to_u32())) {
                (Some(Decl::Sort(Sort::Bv(w))), Some(lo)) => Node::Extract(at(0)?, lo, w),
                _ => un,
            },
            "smt.bv.repeat" => match self.rw_m.int_attr(op, "count").and_then(|i| i.to_u32()) {
                Some(n) => Node::Repeat(at(0)?, n),
                None => un,
            },
            "smt.bv.cmp" => match self.pred(op, &["slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"]) {
                Some(p) => Node::BvCmp(p, at(0)?, at(1)?),
                None => un,
            },
            "smt.int.cmp" => match self.pred(op, &["lt", "le", "gt", "ge"]) {
                Some(p) => Node::IntCmp(p, at(0)?, at(1)?),
                None => un,
            },
            "smt.bv2int" => Node::Bv2Int(at(0)?, self.rw_m.attr(op, "is_signed").is_some()),
            "smt.int2bv" => match self.result_sort(op) {
                Some(Decl::Sort(Sort::Bv(w))) => Node::Int2Bv(at(0)?, w),
                _ => un,
            },
            "smt.int.add" => Node::IntAdd(a),
            "smt.int.sub" => Node::IntSub(at(0)?, at(1)?),
            "smt.int.mul" => Node::IntMul(a),
            "smt.int.div" => Node::IntDiv(at(0)?, at(1)?),
            "smt.int.mod" => Node::IntMod(at(0)?, at(1)?),
            "smt.int.abs" => Node::IntAbs(at(0)?),
            "smt.array.select" => Node::Select(at(0)?, at(1)?),
            "smt.array.store" => Node::Store(at(0)?, at(1)?, at(2)?),
            "smt.array.broadcast" => match self.result_sort(op) {
                Some(Decl::Sort(Sort::Array(index, _))) => Node::Broadcast(at(0)?, *index),
                _ => un,
            },
            _ => return None,
        })
    }

    /// A quantifier: its bound variables are the arguments of the body, which yields the proposition.
    fn quantifier(&mut self, op: OpId, forall: bool) -> Node {
        let Some(&region) = self.module.op(op).regions.first() else { return Node::Unsupported };
        let Some(&block) = self.module.region(region).blocks.first() else { return Node::Unsupported };
        let mut vars = Vec::new();
        for &arg in &self.module.block(block).args {
            match decl_of(self.ctx, self.module, self.module.value(arg).ty) {
                Some(Decl::Sort(s)) => {
                    let id = self.store.fresh_id();
                    let t = self.store.add(Node::Bound(id, s.clone()));
                    self.terms.insert(arg, t);
                    vars.push((id, s));
                }
                _ => return Node::Unsupported,
            }
        }
        let mut body = None;
        let ops: Vec<OpId> = self.module.block_ops(block).collect();
        for o in ops {
            let n = name_of(self.module, o).to_owned();
            if n == "smt.yield" {
                body = self.module.op(o).operands.first().map(|u| u.value);
            } else if n == "smt.exists" || n == "smt.forall" {
                let node = self.quantifier(o, n == "smt.forall");
                let t = self.store.add(node);
                if let Some(r) = self.result(o) {
                    self.terms.insert(r, t);
                }
            } else if let Some(node) = self.build(o) {
                let t = self.store.add(node);
                if let Some(r) = self.result(o) {
                    self.terms.insert(r, t);
                }
            }
        }
        let Some(body) = body else { return Node::Unsupported };
        let body = self.term(body);
        Node::Quant { forall, vars, body }
    }

    /// Reads the ops of the solver body in order; `None` when the body is not one this understands.
    fn walk(&mut self, solver: OpId) -> Option<()> {
        let region = *self.module.op(solver).regions.first()?;
        let blocks = &self.module.region(region).blocks;
        let [block] = blocks.as_slice() else { return None };
        let block = *block;
        let args: Vec<ValueId> = self.module.block(block).args.to_vec();
        let inputs: Vec<ValueId> = self.module.op(solver).operands.iter().map(|u| u.value).collect();
        if args.len() != inputs.len() {
            return None;
        }
        for (a, i) in args.into_iter().zip(inputs) {
            self.plan.subst.push((a, i));
            self.resolved.insert(a, i);
        }
        let ops: Vec<OpId> = self.module.block_ops(block).collect();
        let last = *ops.last()?;
        if name_of(self.module, last) != "smt.yield" {
            return None;
        }
        for op in ops {
            let name = name_of(self.module, op).to_owned();
            match name.as_str() {
                "smt.yield" => {
                    self.plan.results = self.module.op(op).operands.iter().map(|u| self.resolve(u.value)).collect();
                }
                "smt.assert" => {
                    let a = self.args(op);
                    self.assertions.extend(a.first());
                }
                "smt.push" => {
                    let n = self.rw_m.int_attr(op, "count").and_then(|i| i.to_usize()).unwrap_or(1);
                    for _ in 0..n {
                        self.marks.push(self.assertions.len());
                    }
                }
                "smt.pop" => {
                    let n = self.rw_m.int_attr(op, "count").and_then(|i| i.to_usize()).unwrap_or(1);
                    for _ in 0..n {
                        let at = self.marks.pop().unwrap_or(0);
                        self.assertions.truncate(at);
                    }
                }
                "smt.reset" => {
                    self.assertions.clear();
                    self.marks.clear();
                }
                "smt.set_logic" => {}
                "smt.declare_fun" => {
                    let r = self.result(op)?;
                    match self.result_sort(op) {
                        Some(Decl::Sort(s)) => {
                            let t = self.store.var(s);
                            self.terms.insert(r, t);
                        }
                        Some(Decl::Func(dom, range)) => {
                            let f = self.store.declare_func(dom, range);
                            self.funcs.insert(r, f);
                        }
                        None => {
                            let t = self.store.add(Node::Unsupported);
                            self.terms.insert(r, t);
                        }
                    }
                }
                "smt.apply_func" => {
                    let values: Vec<ValueId> = self.module.op(op).operands.iter().map(|u| u.value).collect();
                    let f = self.funcs.get(values.first()?).copied();
                    let args: Vec<T> = values.iter().skip(1).map(|&v| self.term(v)).collect();
                    let node = match f {
                        Some(f) => Node::App(f, args),
                        None => Node::Unsupported,
                    };
                    let t = self.store.add(node);
                    self.terms.insert(self.result(op)?, t);
                }
                "smt.exists" | "smt.forall" => {
                    let node = self.quantifier(op, name == "smt.forall");
                    let t = self.store.add(node);
                    self.terms.insert(self.result(op)?, t);
                }
                "smt.check" => {
                    let verdict = self.store.check(&self.assertions);
                    let which = match verdict {
                        Verdict::Sat => 0,
                        Verdict::Unknown => 1,
                        Verdict::Unsat => 2,
                    };
                    let region = *self.module.op(op).regions.get(which)?;
                    let [inner] = self.module.region(region).blocks.as_slice() else { return None };
                    let inner_ops: Vec<OpId> = self.module.block_ops(*inner).collect();
                    let tail = *inner_ops.last()?;
                    if name_of(self.module, tail) != "smt.yield" {
                        return None;
                    }
                    for &o in &inner_ops[..inner_ops.len() - 1] {
                        self.concrete(o)?;
                    }
                    let yielded: Vec<ValueId> = self.module.op(tail).operands.iter().map(|u| self.resolve(u.value)).collect();
                    let results: Vec<ValueId> = self.module.op(op).results.iter().map(|&(v, _)| v).collect();
                    if yielded.len() != results.len() {
                        return None;
                    }
                    for (r, y) in results.into_iter().zip(yielded) {
                        self.plan.subst.push((r, y));
                        self.resolved.insert(r, y);
                    }
                }
                n if n.starts_with("smt.") => {
                    let node = self.build(op)?;
                    let t = self.store.add(node);
                    if let Some(r) = self.result(op) {
                        self.terms.insert(r, t);
                    }
                }
                _ => self.concrete(op)?,
            }
        }
        Some(())
    }

    /// An op that is not SMT stays, hoisted out of the solver.
    fn concrete(&mut self, op: OpId) -> Option<()> {
        if name_of(self.module, op).starts_with("smt.") || holds_smt(self.module, op) {
            return None;
        }
        self.plan.moves.push(op);
        Some(())
    }
}

fn patterns(set: &mut PatternSet) {
    set.on("smt.solver").named("smt-solver").run(solver);
    // the ops inside a solver go with it. A pattern that never matches says they have a lowering (the solver's), so that checking the module for MLIR
    // does not take them for ops with none; one outside any solver stays, and is reported where the module is checked as lowered.
    for &name in lowered() {
        if name != "smt.solver" {
            set.on(name).named("smt-inside-solver").run(|_, _| None);
        }
    }
}

fn solver(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let plan = {
        let (module, ctx) = (rw.module(), rw.ctx());
        let mut walk = Walk {
            ctx,
            module,
            rw_m: rw.m(),
            store: Store::new(),
            terms: HashMap::new(),
            funcs: HashMap::new(),
            assertions: Vec::new(),
            marks: Vec::new(),
            plan: Plan { moves: Vec::new(), subst: Vec::new(), results: Vec::new() },
            resolved: HashMap::new(),
        };
        walk.walk(op)?;
        walk.plan
    };
    if plan.results.len() != rw.results(op).len() {
        return None;
    }
    // the inputs first, then the ops in order, then what each check gave
    for &(from, to) in &plan.subst {
        rw.replace_all_uses(from, to);
    }
    for &o in &plan.moves {
        rw.move_before(o, op)?;
    }
    rw.replace(op, &plan.results)
}
