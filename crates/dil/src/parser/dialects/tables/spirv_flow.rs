//! The structure, memory and control flow of `spirv`: `spirv.module` and `spirv.func`, calls and returns, function-storage variables and the pointers into them, and the structured
//! selections and loops. They lower to what the VM runs: `spirv.module` gives its functions to the module around it (the names of two SPIR-V modules in one file must differ), `spirv.func`
//! is a `func.func`, a variable is stack memory (`ptr.alloca`), `Load` and `Store` are `ptr.load` and `ptr.store`, an `AccessChain` steps the pointer with `ptr.field` (structs) and
//! `ptr.offset` (arrays and vectors), and `spirv.mlir.selection` and `spirv.mlir.loop` are blocks with `cf` branches, `spirv.mlir.merge` branching to what follows.
//!
//! ```text
//! spirv.module Logical GLSL450 {
//!   spirv.func @f(%a: i32) -> i32 "None" {
//!     %v = spirv.Variable init(%a) : !spirv.ptr<i32, Function>
//!     %x = spirv.Load "Function" %v : i32
//!     spirv.ReturnValue %x : i32
//!   }
//! }
//! ```
//!
//! Not here: `spirv.GlobalVariable` (it needs a device), `spirv.Switch`, `spirv.mlir.addressof` and `referenceof`, the spec constants, pointers in other storage classes than `Function`.

use smallvec::SmallVec;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue,
            flags::OpFlags,
            ids::{BlockId, OpId, TypeId, ValueId},
            loc::TokenSpanIndex,
            op::RegionKind,
            types::{Type, TypeSig},
        },
        rewrite::{OpSpec, PatternSet, Rewriter},
    },
};

type Rw<'a, 'b> = Rewriter<'a, 'b>;

pub(super) const NAMES: &[&str] = &[
    "spirv.module",
    "spirv.func",
    "spirv.Return",
    "spirv.ReturnValue",
    "spirv.FunctionCall",
    "spirv.Branch",
    "spirv.BranchConditional",
    "spirv.mlir.selection",
    "spirv.mlir.loop",
    "spirv.mlir.merge",
    "spirv.Unreachable",
    "spirv.Variable",
    "spirv.Load",
    "spirv.Store",
    "spirv.AccessChain",
];

// MARK: Syntax

fn params(p: &mut Parser) {
    let m = p.start();
    if p.expect(LParen) {
        p.delimited(RParen, Some(Comma), |p| {
            let item = p.start();
            if p.at(Percentage) {
                p.value_def();
                if p.expect(Colon) {
                    p.ty();
                }
            } else {
                p.ty();
            }
            if p.at(LBrace) {
                p.attr_dict();
            }
            item.complete(p, NodeKind::ParamItem);
        });
    }
    m.complete(p, NodeKind::ParamList);
}

/// `[ "Volatile" ]`, `[ "Aligned", 4 ]`: how memory is touched, which changes nothing here.
fn skip_access(p: &mut Parser) {
    if p.eat(LBracket) {
        while !p.at(RBracket) && !p.at_eof() {
            p.bump_any();
        }
        p.expect(RBracket);
    }
}

pub(super) fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        // spirv.module [@name] Logical GLSL450 [requires #spirv.vce<…>] [attributes {…}] { … }
        "spirv.module" => {
            if p.at(At) {
                p.symbol_ref();
            }
            while p.at(Identifier) && p.cur_text() != "requires" && p.cur_text() != "attributes" {
                p.bump_any();
            }
            if p.opt_keyword("requires") {
                p.attr_value();
            }
            p.opt_attributes();
            p.region();
        }
        // spirv.func @f(%a: i32) -> i32 "None" { … }
        "spirv.func" => {
            p.symbol_ref();
            params(p);
            p.opt_result_types();
            if p.at(StringLiteral) {
                p.attr_value_untyped();
            }
            p.opt_attributes();
            if p.at(LBrace) {
                p.region();
            }
        }
        "spirv.Return" | "spirv.Unreachable" => {
            p.opt_attr_dict();
        }
        "spirv.ReturnValue" => {
            p.value_use();
            p.opt_attr_dict();
            p.colon_type();
        }
        // %r = spirv.FunctionCall @f(%a, %b) : (i32, i32) -> i32
        "spirv.FunctionCall" => {
            p.symbol_ref();
            p.operands_in(LParen, RParen);
            p.opt_attr_dict();
            p.colon_type();
        }
        "spirv.Branch" => {
            p.successor();
        }
        // spirv.BranchConditional %c [1, 2], ^t(%a: i32), ^f
        "spirv.BranchConditional" => {
            p.value_use();
            skip_access(p);
            p.expect(Comma);
            p.successor();
            p.expect(Comma);
            p.successor();
        }
        // %r:2 = spirv.mlir.selection -> i32, i32 { … }
        "spirv.mlir.selection" | "spirv.mlir.loop" => {
            if p.eat(Arrow) {
                let m = p.start();
                if p.at(LParen) {
                    p.bump_any();
                    p.delimited(RParen, Some(Comma), |p| {
                        p.ty();
                    });
                } else {
                    p.ty();
                    while p.eat(Comma) {
                        p.ty();
                    }
                }
                m.complete(p, NodeKind::ExprList);
            }
            p.opt_attributes();
            p.region();
        }
        "spirv.mlir.merge" => {
            p.opt_attr_dict();
            p.operands();
            if p.at(Colon) {
                p.colon_types();
            }
        }
        // %v = spirv.Variable [init(%x)] : !spirv.ptr<i32, Function>
        "spirv.Variable" => {
            if p.opt_keyword("init") {
                p.expect(LParen);
                p.value_use();
                p.expect(RParen);
            }
            p.opt_attr_dict();
            p.colon_type();
        }
        // %x = spirv.Load "Function" %p ["Volatile"] : i32
        "spirv.Load" => {
            p.attr_value_untyped();
            p.value_use();
            skip_access(p);
            p.opt_attr_dict();
            p.colon_type();
        }
        // spirv.Store "Function" %p, %x ["Aligned", 4] : i32
        "spirv.Store" => {
            p.attr_value_untyped();
            p.value_use();
            p.expect(Comma);
            p.value_use();
            skip_access(p);
            p.opt_attr_dict();
            p.colon_type();
        }
        // %q = spirv.AccessChain %p[%i, %j] : !spirv.ptr<!spirv.array<4 x i32>, Function>, i32, i32 -> !spirv.ptr<i32, Function>
        "spirv.AccessChain" => {
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.opt_attr_dict();
            p.colon_types();
            if p.eat(Arrow) {
                p.ty();
            }
        }
        _ => return CstParserResult::Skip,
    }
    CstParserResult::Success
}

fn is_type_node(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType)
}

/// The type a `!spirv.ptr<T, Class>` node leads to.
fn pointee(cx: &mut OpConv, node: crate::parser::cst::NodeId) -> Option<TypeId> {
    let body = cx.find_in(node, NodeKind::AttrDialect)?;
    for c in cx.children(body) {
        let c = if cx.kind(c) == NodeKind::AttrValue { cx.children(c).first().copied().unwrap_or(c) } else { c };
        if is_type_node(cx.kind(c)) {
            return Some(cx.ty(c));
        }
    }
    None
}

/// The first type written after the colon, as a node.
fn first_colon_node(cx: &mut OpConv) -> Option<crate::parser::cst::NodeId> {
    let sign = cx.find(NodeKind::TypeSign)?;
    let first = cx.children(sign).first().copied()?;
    if cx.kind(first) == NodeKind::ExprList {
        cx.children(first).first().copied()
    } else {
        Some(first)
    }
}

fn function(cx: &mut OpConv) {
    let Some(sym) = cx.find(NodeKind::SymboldRef) else { return };
    let Some(name_node) = cx.find_in(sym, NodeKind::Name) else { return };
    let name = cx.name_text(name_node);
    let at = cx.at_node(name_node);
    cx.set_sym_name_at(&name, at);
    let sym_attr = cx.str_attr(&name);
    cx.add_flags(OpFlags::SYMBOL | OpFlags::ISOLATED_FROM_ABOVE);
    let mut inputs: SmallVec<[TypeId; 1]> = SmallVec::new();
    let mut named: Vec<(String, TypeId)> = Vec::new();
    if let Some(list) = cx.find(NodeKind::ParamList) {
        for item in cx.children(list) {
            if cx.kind(item) != NodeKind::ParamItem {
                continue;
            }
            let ty = cx.children(item).into_iter().find(|&n| is_type_node(cx.kind(n))).map(|n| cx.ty(n)).unwrap_or(TypeId::POISON);
            inputs.push(ty);
            if let Some(def) = cx.find_in(item, NodeKind::ValueDef) {
                let pname: String = cx.tokens_of(def).iter().skip(1).map(|&t| cx.token_text(t)).collect();
                named.push((pname, ty));
            }
        }
    }
    let mut outputs: SmallVec<[TypeId; 1]> = SmallVec::new();
    for node in cx.nodes() {
        let kind = cx.kind(node);
        if kind == NodeKind::ExprList || is_type_node(kind) {
            outputs = cx.types(node).into_iter().collect();
            break;
        }
    }
    let func_ty = cx.intern_type(Type::Func(TypeSig { inputs, outputs }));
    let ty_attr = cx.type_attr(func_ty);
    cx.set_attrs(&[("sym_name", sym_attr), ("function_type", ty_attr)]);
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    if let Some(region) = cx.find(NodeKind::Region) {
        cx.region_with(region, RegionKind::SsaCfg, &named);
    }
    cx.results(&[]);
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    if !NAMES.contains(&name) {
        return ConvertResult::Skip;
    }
    let ptr = cx.intern_type(Type::Ptr);
    let i1 = cx.intern_type(Type::Integer(1));
    match name {
        "spirv.module" => {
            cx.add_flags(OpFlags::SYMBOL_TABLE | OpFlags::ISOLATED_FROM_ABOVE);
            if let Some(sym) = cx.find(NodeKind::SymboldRef) {
                if let Some(n) = cx.find_in(sym, NodeKind::Name) {
                    let text = cx.name_text(n);
                    let at = cx.at_node(n);
                    cx.set_sym_name_at(&text, at);
                    cx.add_flags(OpFlags::SYMBOL);
                }
            }
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            if let Some(region) = cx.find(NodeKind::Region) {
                cx.region_with(region, RegionKind::Graph, &[]);
            }
            cx.results(&[]);
        }
        "spirv.func" => function(cx),
        "spirv.Return" | "spirv.Unreachable" => {
            cx.add_flags(OpFlags::TERMINATOR);
            cx.results(&[]);
        }
        "spirv.ReturnValue" => {
            cx.add_flags(OpFlags::TERMINATOR);
            let ty = cx.colon_type();
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                cx.operand(u, ty);
            }
            cx.results(&[]);
        }
        "spirv.FunctionCall" => {
            let sig = cx.colon_type().and_then(|t| match cx.type_of(t) {
                Some(Type::Func(sig)) => Some(sig),
                _ => None,
            });
            let Some(sig) = sig else {
                let at = cx.at();
                cx.unsupported(at, "a call without a function type");
                return ConvertResult::Success;
            };
            if let Some(callee) = cx.find(NodeKind::SymboldRef) {
                let callee = cx.attr(callee);
                cx.set_attr("callee", callee);
            }
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (i, u) in uses.into_iter().enumerate() {
                    cx.operand(u, sig.inputs.get(i).copied());
                }
            }
            cx.results(&sig.outputs);
        }
        "spirv.Branch" => {
            cx.add_flags(OpFlags::TERMINATOR);
            for s in cx.find_all(NodeKind::Successor) {
                cx.successor(s);
            }
            cx.results(&[]);
        }
        "spirv.BranchConditional" => {
            cx.add_flags(OpFlags::TERMINATOR);
            if let Some(cond) = cx.find(NodeKind::ValueUse) {
                cx.operand(cond, Some(i1));
            }
            for s in cx.find_all(NodeKind::Successor) {
                cx.successor(s);
            }
            cx.results(&[]);
        }
        "spirv.mlir.selection" | "spirv.mlir.loop" => {
            let mut results: Vec<TypeId> = Vec::new();
            for n in cx.nodes() {
                if cx.kind(n) == NodeKind::ExprList {
                    results = cx.types(n);
                }
            }
            if let Some(region) = cx.find(NodeKind::Region) {
                cx.region(region);
            }
            cx.results(&results);
        }
        "spirv.mlir.merge" => {
            cx.add_flags(OpFlags::TERMINATOR);
            let types = cx.colon_types();
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (i, u) in uses.into_iter().enumerate() {
                    cx.operand(u, types.get(i).copied());
                }
            }
            cx.results(&[]);
        }
        "spirv.Variable" => {
            let node = first_colon_node(cx);
            let elem = node.and_then(|n| pointee(cx, n));
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                cx.operand(u, elem);
            }
            if let Some(t) = elem {
                let a = cx.type_attr(t);
                cx.set_attr("elem", a);
            }
            cx.results(&[ptr]);
        }
        "spirv.Load" => {
            let ty = cx.colon_type();
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                cx.operand(u, Some(ptr));
            }
            cx.results(&ty.into_iter().collect::<Vec<_>>());
        }
        "spirv.Store" => {
            let ty = cx.colon_type();
            let uses: Vec<_> = cx.nodes().into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
            for (i, u) in uses.into_iter().enumerate() {
                cx.operand(u, if i == 0 { Some(ptr) } else { ty });
            }
            cx.results(&[]);
        }
        "spirv.AccessChain" => {
            let node = first_colon_node(cx);
            let base = node.and_then(|n| pointee(cx, n));
            if let Some(t) = base {
                let a = cx.type_attr(t);
                cx.set_attr("base_elem", a);
            }
            let types = cx.colon_types();
            let mut uses = Vec::new();
            for n in cx.nodes() {
                match cx.kind(n) {
                    NodeKind::ValueUse => uses.push(n),
                    NodeKind::OperandList => uses.extend(cx.children(n).into_iter().filter(|&c| cx.kind(c) == NodeKind::ValueUse)),
                    _ => {}
                }
            }
            for (i, u) in uses.into_iter().enumerate() {
                cx.operand(u, if i == 0 { Some(ptr) } else { types.get(i).copied() });
            }
            cx.results(&[ptr]);
        }
        _ => return ConvertResult::Skip,
    }
    ConvertResult::Success
}

// MARK: Lowering

fn operands_of(rw: &Rw, op: OpId) -> Vec<ValueId> {
    rw.module().op(op).operands.iter().map(|u| u.value).collect()
}

fn type_attr(rw: &Rw, op: OpId, key: &str) -> Option<TypeId> {
    match rw.m().attr(op, key)? {
        AttrValue::Type(t, _) => Some(*t),
        _ => None,
    }
}

fn successors_of(rw: &Rw, op: OpId) -> Vec<(BlockId, Vec<ValueId>)> {
    rw.module().op(op).successors.iter().map(|s| (s.block, s.args.iter().map(|u| u.value).collect())).collect()
}

fn is_named(rw: &Rw, op: OpId, name: &str) -> bool {
    rw.module().get_string(rw.module().op(op).name) == name
}

/// A selection or a loop: its blocks go where it is, and each `spirv.mlir.merge` branches to what follows, taking the values it yields.
fn lower_structured(rw: &mut Rw, op: OpId) -> Option<()> {
    let region = *rw.module().op(op).regions.first()?;
    let entry = *rw.module().region(region).blocks.first()?;
    let (block, next) = (rw.module().op(op).parent, rw.module().op(op).next);
    if !block.is_valid() || !next.is_valid() {
        return None;
    }
    let blocks = rw.blocks_of(region);
    let types: Vec<TypeId> = rw.results(op).iter().map(|&r| rw.module().value(r).ty).collect();
    let end = rw.split_block(next);
    let args: Vec<ValueId> = types.iter().map(|&t| rw.add_block_arg(end, t)).collect();
    rw.inline_region_after(region, block);
    for b in blocks {
        let Some(term) = rw.terminator(b).filter(|&t| is_named(rw, t, "spirv.mlir.merge")) else { continue };
        let values = operands_of(rw, term);
        rw.create_before(term, OpSpec::new("cf.br").successor(end, &values));
        rw.erase(term);
    }
    rw.create_at_end(block, OpSpec::new("cf.br").successor(entry, &[]));
    rw.replace(op, &args)
}

pub(super) fn patterns(set: &mut PatternSet) {
    set.on("spirv.module").named("spirv-structure").run(|rw, op| {
        let region = *rw.module().op(op).regions.first()?;
        let ops: Vec<OpId> = rw.blocks_of(region).into_iter().flat_map(|b| rw.module().block_ops(b).collect::<Vec<_>>()).collect();
        for inner in ops {
            rw.move_before(inner, op)?;
        }
        rw.erase(op)
    });
    set.on("spirv.func").named("spirv-structure").run(|rw, op| rw.modify(op, |m| m.rename("func.func")));
    set.on("spirv.Return").named("spirv-structure").run(|rw, op| rw.replace_with(op, OpSpec::new("func.return")));
    set.on("spirv.ReturnValue").named("spirv-structure").run(|rw, op| {
        let values = operands_of(rw, op);
        rw.replace_with(op, OpSpec::new("func.return").operands(&values))
    });
    set.on("spirv.Unreachable").named("spirv-structure").run(|rw, op| rw.replace_with(op, OpSpec::new("llvm.unreachable")));
    set.on("spirv.FunctionCall").named("spirv-structure").run(|rw, op| {
        let operands = operands_of(rw, op);
        let callee = rw.m().attr(op, "callee")?.clone();
        let attr = rw.ctx().intern_attr(callee);
        let mut spec = OpSpec::new("func.call").operands(&operands).attr("callee", attr);
        for r in rw.results(op) {
            spec = spec.result(rw.module().value(r).ty);
        }
        rw.replace_with(op, spec)
    });
    set.on("spirv.Branch").named("spirv-structure").run(|rw, op| {
        let (block, args) = successors_of(rw, op).into_iter().next()?;
        rw.replace_with(op, OpSpec::new("cf.br").successor(block, &args))
    });
    set.on("spirv.BranchConditional").named("spirv-structure").run(|rw, op| {
        let [c] = <[ValueId; 1]>::try_from(operands_of(rw, op)).ok()?;
        let s = successors_of(rw, op);
        let ((tb, ta), (fb, fa)) = (s.first()?, s.get(1)?);
        rw.replace_with(op, OpSpec::new("cf.cond_br").operand(c).successor(*tb, ta).successor(*fb, fa))
    });
    // the merge is lowered with the construct it ends (a pattern that never matches says the op has a lowering)
    set.on("spirv.mlir.merge").named("spirv-structure").run(|_, _| None);
    set.on("spirv.mlir.selection").named("spirv-structure").run(lower_structured);
    set.on("spirv.mlir.loop").named("spirv-structure").run(lower_structured);
    set.on("spirv.Variable").named("spirv-memory").run(|rw, op| {
        let ptr_ty = rw.module().value(*rw.results(op).first()?).ty;
        let elem = type_attr(rw, op, "elem")?;
        let size = crate::parser::ir::layout::layout_of(rw.module(), rw.ctx(), elem)?.size as usize;
        let bytes = super::spirv_composite::index_k(rw, op, size);
        let made = rw.create_before(op, OpSpec::new("ptr.alloca").operand(bytes).result(ptr_ty));
        let p = rw.results(made)[0];
        if let Some(&init) = operands_of(rw, op).first() {
            rw.create_before(op, OpSpec::new("ptr.store").operands(&[init, p]));
        }
        rw.replace(op, &[p])
    });
    set.on("spirv.Load").named("spirv-memory").run(|rw, op| {
        let [p] = <[ValueId; 1]>::try_from(operands_of(rw, op)).ok()?;
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        rw.replace_with(op, OpSpec::new("ptr.load").operand(p).result(ty))
    });
    set.on("spirv.Store").named("spirv-memory").run(|rw, op| {
        let [p, v] = <[ValueId; 2]>::try_from(operands_of(rw, op)).ok()?;
        rw.replace_with(op, OpSpec::new("ptr.store").operands(&[v, p]))
    });
    set.on("spirv.AccessChain").named("spirv-memory").run(|rw, op| {
        let operands = operands_of(rw, op);
        let ptr_ty = rw.module().value(*rw.results(op).first()?).ty;
        let mut current = *operands.first()?;
        let mut ty = type_attr(rw, op, "base_elem")?;
        let index_ty = rw.ctx().intern_type(Type::Index);
        for &i in &operands[1..] {
            match rw.ctx().get_type(ty.base())?.clone() {
                Type::Aggregate { fields, .. } => {
                    let n = usize::try_from(rw.const_int(i)?).ok()?;
                    let field_ty = fields.get(n)?.ty;
                    let name = rw.module().intern_string(&n.to_string());
                    let field = rw.ctx().intern_attr(AttrValue::Str(name, TokenSpanIndex::INVALID));
                    let agg = rw.ctx().intern_attr(AttrValue::Type(ty, TokenSpanIndex::INVALID));
                    let made = rw.create_before(op, OpSpec::new("ptr.field").operand(current).result(ptr_ty).attr("type", agg).attr("field", field));
                    current = rw.results(made)[0];
                    ty = field_ty;
                }
                Type::Array { elem, .. } | Type::Vector { elem, .. } => {
                    let at = {
                        let made = rw.create_before(op, OpSpec::new("arith.index_cast").operand(i).result(index_ty));
                        rw.results(made)[0]
                    };
                    let e = rw.ctx().intern_attr(AttrValue::Type(elem, TokenSpanIndex::INVALID));
                    let made = rw.create_before(op, OpSpec::new("ptr.offset").operands(&[current, at]).result(ptr_ty).attr("elem", e));
                    current = rw.results(made)[0];
                    ty = elem;
                }
                _ => return None,
            }
        }
        rw.replace(op, &[current])
    });
}
