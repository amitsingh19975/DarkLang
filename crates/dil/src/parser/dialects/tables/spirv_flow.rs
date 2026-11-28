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
//! `spirv.Switch` is a `cf.switch`, `Kill` a `cf.panic` (the invocation ends), `CopyMemory` a load and a store. A global variable of a class a host has (`Private`, `UniformConstant`, `Function`) is an
//! `llvm.mlir.global` (data of the runtime) that `spirv.mlir.addressof` takes the address of; a specialization constant is the same, holding its default value, and `referenceof` loads it;
//! `SpecConstantOperation` is the op it wraps. The globals of a device's classes (`Input`, `Output`, `Uniform`, `StorageBuffer`, `Workgroup`, `PushConstant`, …) stay behind a `khronos` target (`E203`).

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
    "spirv.Switch",
    "spirv.Kill",
    "spirv.CopyMemory",
    "spirv.GlobalVariable",
    "spirv.mlir.addressof",
    "spirv.mlir.referenceof",
    "spirv.SpecConstant",
    "spirv.SpecConstantComposite",
    "spirv.SpecConstantOperation",
    "spirv.mlir.yield",
];

/// The storage classes a global variable can have where there is one memory: `Private` (one per invocation, and a host runs one), `UniformConstant` (read-only) and `Function`.
/// The others (`Input`, `Output`, `Uniform`, `StorageBuffer`, `Workgroup`, `PushConstant`, …) are a device's.
pub(crate) fn host_global_class(class: &str) -> bool {
    matches!(class, "Private" | "UniformConstant" | "Function")
}

/// The storage classes of the pointers a program can make on a host: those of a global that it has, memory in general (`CrossWorkgroup`), and `Generic`.
pub(crate) fn host_pointer_class(class: &str) -> bool {
    host_global_class(class) || matches!(class, "CrossWorkgroup" | "Generic")
}

/// The storage class written in a `!spirv.ptr<T, Class>`.
fn class_of(text: &str) -> Option<String> {
    let inside = text.trim().strip_suffix('>')?;
    Some(inside.rsplit(',').next()?.trim().to_owned())
}

/// The storage class written as a string before the pointer (`spirv.Load "Function" %p`), as the `storage_class` attribute.
fn literal_class(cx: &mut OpConv) {
    if let Some(node) = cx.children(cx.node()).into_iter().find(|&n| cx.kind(n) == NodeKind::AttrValue) {
        let a = cx.attr(node);
        if matches!(cx.ctx().get_attr(a), Some(AttrValue::Str(..))) {
            cx.set_attr("storage_class", a);
        }
    }
}

/// The symbol an op defines, written first.
fn module_symbol(cx: &mut OpConv) {
    let Some(sym) = cx.find(NodeKind::SymboldRef) else { return };
    let Some(n) = cx.find_in(sym, NodeKind::Name) else { return };
    let name = cx.name_text(n);
    let at = cx.at_node(n);
    cx.set_sym_name_at(&name, at);
    let a = cx.str_attr(&name);
    cx.set_attr("sym_name", a);
    cx.add_flags(OpFlags::SYMBOL);
}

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
        "spirv.Return" | "spirv.Unreachable" | "spirv.Kill" => {
            p.opt_attr_dict();
        }
        // spirv.Switch %selector : i32, [ default: ^bb1(%a : i32), 0: ^bb1(%b : i32), 1: ^bb3 ]
        "spirv.Switch" => {
            p.value_use();
            if p.expect(Colon) {
                p.ty();
            }
            if p.expect(Comma) && p.expect(LBracket) {
                p.delimited(RBracket, Some(Comma), |p| {
                    let case = p.start();
                    if !p.opt_keyword("default") {
                        p.attr_value_untyped();
                    }
                    if p.expect(Colon) {
                        p.successor();
                    }
                    case.complete(p, NodeKind::SwitchCase);
                });
            }
            p.opt_attr_dict();
        }
        // spirv.GlobalVariable @var [initializer(@c)] [bind(1, 2)] [built_in("Name")] [{attrs}] : !spirv.ptr<f32, Private>
        "spirv.GlobalVariable" => {
            p.symbol_ref();
            if p.opt_keyword("initializer") {
                p.expect(LParen);
                p.symbol_ref();
                p.expect(RParen);
            }
            if p.opt_keyword("bind") {
                p.expect(LParen);
                p.attr_value_untyped();
                p.expect(Comma);
                p.attr_value_untyped();
                p.expect(RParen);
            }
            if p.opt_keyword("built_in") {
                p.expect(LParen);
                p.attr_value_untyped();
                p.expect(RParen);
            }
            p.opt_attr_dict();
            p.colon_type();
        }
        // %p = spirv.mlir.addressof @var : !spirv.ptr<f32, Private>        %c = spirv.mlir.referenceof @spec : i32
        "spirv.mlir.addressof" | "spirv.mlir.referenceof" => {
            p.symbol_ref();
            p.opt_attr_dict();
            p.colon_type();
        }
        // spirv.SpecConstant @c [spec_id(5)] = 42 : i32
        "spirv.SpecConstant" => {
            p.symbol_ref();
            if p.opt_keyword("spec_id") {
                p.expect(LParen);
                p.attr_value_untyped();
                p.expect(RParen);
            }
            p.expect(Eq);
            p.attr_value();
            if p.at(Colon) {
                p.colon_type();
            }
        }
        // spirv.SpecConstantComposite @c (@a, @b) : !spirv.struct<i32, f32>
        "spirv.SpecConstantComposite" => {
            p.symbol_ref();
            p.expect(LParen);
            p.delimited(RParen, Some(Comma), |p| {
                p.symbol_ref();
            });
            p.colon_type();
        }
        // %c = spirv.SpecConstantOperation wraps "spirv.IAdd"(%a, %b) : (i32, i32) -> i32
        "spirv.SpecConstantOperation" => {
            p.opt_keyword("wraps");
            p.attr_value_untyped();
            p.operands_in(LParen, RParen);
            p.opt_attr_dict();
            p.colon_type();
        }
        // spirv.mlir.yield %c : i32
        "spirv.mlir.yield" => {
            p.opt_attr_dict();
            p.value_use();
            p.colon_type();
        }
        // spirv.CopyMemory "Function" %target, "Function" %source [["Aligned", 4]] : f32
        "spirv.CopyMemory" => {
            p.attr_value_untyped();
            p.value_use();
            p.expect(Comma);
            p.attr_value_untyped();
            p.value_use();
            skip_access(p);
            if p.eat(Comma) {
                skip_access(p);
            }
            p.opt_attr_dict();
            p.colon_type();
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
        "spirv.Return" | "spirv.Unreachable" | "spirv.Kill" => {
            cx.add_flags(OpFlags::TERMINATOR);
            cx.results(&[]);
        }
        "spirv.Switch" => {
            cx.add_flags(OpFlags::TERMINATOR | OpFlags::BRANCH);
            crate::parser::dialects::cf::convert::switch(cx);
            cx.results(&[]);
        }
        "spirv.GlobalVariable" => {
            module_symbol(cx);
            let node = first_colon_node(cx);
            if let Some(t) = node.and_then(|n| pointee(cx, n)) {
                let a = cx.type_attr(t);
                cx.set_attr("elem", a);
            }
            if let Some(class) = node.and_then(|n| class_of(&cx.text_of(n))) {
                let a = cx.str_attr(&class);
                cx.set_attr("storage_class", a);
            }
            // the second symbol written is what starts the variable
            if let Some(init) = cx.find_all(NodeKind::SymboldRef).get(1).copied() {
                let a = cx.attr(init);
                cx.set_attr("initializer", a);
            }
            cx.results(&[]);
        }
        "spirv.mlir.addressof" | "spirv.mlir.referenceof" => {
            cx.add_flags(OpFlags::PURE);
            let node = first_colon_node(cx);
            let ty = cx.colon_type();
            if let Some(sym) = cx.find(NodeKind::SymboldRef) {
                let a = cx.attr(sym);
                cx.set_attr(if name == "spirv.mlir.addressof" { "variable" } else { "spec_const" }, a);
            }
            if name == "spirv.mlir.addressof" {
                if let Some(class) = node.and_then(|n| class_of(&cx.text_of(n))) {
                    let a = cx.str_attr(&class);
                    cx.set_attr("storage_class", a);
                }
            }
            cx.results(&ty.into_iter().collect::<Vec<_>>());
        }
        "spirv.SpecConstant" => {
            module_symbol(cx);
            let value = cx.children(cx.node()).into_iter().filter(|&n| cx.kind(n) == NodeKind::AttrValue).last();
            if let Some(node) = value {
                let mut v = cx.attr(node);
                // `= 42 : i32` carries its type; `= true` is a boolean
                if !matches!(cx.ctx().get_attr(v), Some(AttrValue::Typed { .. } | AttrValue::Bool(..))) {
                    if let Some(t) = cx.colon_type() {
                        v = cx.intern_attr(AttrValue::Typed { value: v, ty: t, span: crate::parser::ir::loc::TokenSpanIndex::INVALID });
                    }
                }
                cx.set_attr("default_value", v);
            }
            cx.results(&[]);
        }
        "spirv.SpecConstantComposite" => {
            module_symbol(cx);
            let parts: Vec<_> = cx.find_all(NodeKind::SymboldRef).into_iter().skip(1).map(|s| cx.attr(s)).collect();
            let items: Vec<AttrValue> = parts.into_iter().filter_map(|a| cx.ctx().get_attr(a).cloned()).collect();
            let list = cx.intern_attr(AttrValue::List(items, crate::parser::ir::loc::TokenSpanIndex::INVALID));
            cx.set_attr("constituents", list);
            if let Some(t) = cx.colon_type() {
                let a = cx.type_attr(t);
                cx.set_attr("type", a);
            }
            cx.results(&[]);
        }
        "spirv.SpecConstantOperation" => {
            cx.add_flags(OpFlags::PURE);
            let sig = cx.colon_type().and_then(|t| match cx.type_of(t) {
                Some(Type::Func(sig)) => Some(sig),
                _ => None,
            });
            let Some(sig) = sig else {
                let at = cx.at();
                cx.unsupported(at, "a specialization constant operation without a function type");
                return ConvertResult::Success;
            };
            if let Some(node) = cx.children(cx.node()).into_iter().find(|&n| cx.kind(n) == NodeKind::AttrValue) {
                let a = cx.attr(node);
                cx.set_attr("wrapped", a);
            }
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (i, u) in uses.into_iter().enumerate() {
                    cx.operand(u, sig.inputs.get(i).copied());
                }
            }
            cx.results(&sig.outputs);
        }
        "spirv.mlir.yield" => {
            cx.add_flags(OpFlags::TERMINATOR);
            let ty = cx.colon_type();
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                cx.operand(u, ty);
            }
            cx.results(&[]);
        }
        "spirv.CopyMemory" => {
            literal_class(cx);
            let ty = cx.colon_type();
            if let Some(t) = ty {
                let a = cx.type_attr(t);
                cx.set_attr("elem", a);
            }
            let uses: Vec<_> = cx.nodes().into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
            for u in uses {
                cx.operand(u, Some(ptr));
            }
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
            if let Some(class) = node.and_then(|n| class_of(&cx.text_of(n))) {
                let a = cx.str_attr(&class);
                cx.set_attr("storage_class", a);
            }
            cx.results(&[ptr]);
        }
        "spirv.Load" => {
            literal_class(cx);
            let ty = cx.colon_type();
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                cx.operand(u, Some(ptr));
            }
            cx.results(&ty.into_iter().collect::<Vec<_>>());
        }
        "spirv.Store" => {
            literal_class(cx);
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

/// `spirv.module` gives what it holds to the module around it, and the symbols that hold data (global variables, specialization constants) become the data of the program: they are
/// lowered where all the module is, as a global is started by another symbol that a copy of one function does not have.
pub(super) fn module_patterns(set: &mut PatternSet) {
    global_patterns(set);
    set.on("spirv.module").named("spirv-structure").run(|rw, op| {
        let region = *rw.module().op(op).regions.first()?;
        let ops: Vec<OpId> = rw.blocks_of(region).into_iter().flat_map(|b| rw.module().block_ops(b).collect::<Vec<_>>()).collect();
        for inner in ops {
            rw.move_before(inner, op)?;
        }
        rw.erase(op)
    });
}

// MARK: Module-level data

fn unwrap_typed(rw: &Rw, v: &AttrValue) -> Option<AttrValue> {
    match v {
        AttrValue::Typed { value, .. } => Some(rw.ctx().get_attr(*value)?.clone()),
        other => Some(other.clone()),
    }
}

/// Writes the constant `value` of type `ty` where `buf` starts, as the VM lays the type out in memory.
fn encode(rw: &Rw, value: &AttrValue, ty: TypeId, buf: &mut [u8]) -> Option<()> {
    use crate::parser::ir::attr::DenseData;
    let value = unwrap_typed(rw, value)?;
    let put = |buf: &mut [u8], bytes: &[u8]| {
        let n = bytes.len().min(buf.len());
        buf[..n].copy_from_slice(&bytes[..n]);
    };
    // memory on the target: a number in its byte order (dense data is little endian, see `ir::dense`)
    let little = rw.module().target.is_little_endian();
    match rw.ctx().get_type(ty.base())?.clone() {
        Type::Integer(_) | Type::Index => {
            let n = match value {
                AttrValue::Int(id, _) => rw.module().integer(id)?.to_i128()?,
                AttrValue::Bool(b, _) => i128::from(b),
                _ => return None,
            };
            let size = crate::vm::memory::size_of(rw.module(), rw.ctx(), ty).ok()?.min(16).min(buf.len());
            crate::vm::memory::put_uint(&mut buf[..size], n as u128, little);
            Some(())
        }
        Type::Float(k) => {
            let AttrValue::Real(id, _) = value else { return None };
            let real = rw.module().buf.value_store.get_real(&id);
            let f: f64 = real.to_string().replace(' ', "").parse().ok()?;
            let (bits, size) = match k.width() {
                32 => (u128::from((f as f32).to_bits()), 4),
                64 => (u128::from(f.to_bits()), 8),
                _ => return None,
            };
            crate::vm::memory::put_uint(buf.get_mut(..size)?, bits, little);
            Some(())
        }
        Type::Vector { elem, .. } => {
            let each = crate::vm::memory::size_of(rw.module(), rw.ctx(), elem).ok()?;
            match value {
                AttrValue::Dense { data: DenseData::Packed { blob, bits, .. }, .. } => {
                    let data = rw.ctx().get_blob(blob)?;
                    put(buf, data);
                    if !little && bits > 8 {
                        let n = data.len().min(buf.len());
                        for element in buf[..n].chunks_mut(bits as usize / 8) {
                            element.reverse();
                        }
                    }
                    Some(())
                }
                AttrValue::Dense { data: DenseData::Splat(v), .. } => {
                    for chunk in buf.chunks_mut(each) {
                        encode(rw, &v, elem, chunk)?;
                    }
                    Some(())
                }
                // the parts of a vector of constants, written one by one
                AttrValue::List(items, _) => {
                    for (item, chunk) in items.iter().zip(buf.chunks_mut(each)) {
                        encode(rw, item, elem, chunk)?;
                    }
                    Some(())
                }
                _ => None,
            }
        }
        Type::Array { elem, .. } => {
            let each = crate::vm::memory::size_of(rw.module(), rw.ctx(), elem).ok()?;
            let AttrValue::List(items, _) = value else { return None };
            for (item, chunk) in items.iter().zip(buf.chunks_mut(each)) {
                encode(rw, item, elem, chunk)?;
            }
            Some(())
        }
        Type::Aggregate { fields, .. } => {
            let AttrValue::List(items, _) = value else { return None };
            let offsets = crate::parser::ir::layout::field_offsets(rw.module(), rw.ctx(), ty)?;
            for ((item, field), at) in items.iter().zip(&fields).zip(offsets) {
                let at = usize::try_from(at).ok()?;
                encode(rw, item, field.ty, buf.get_mut(at..)?)?;
            }
            Some(())
        }
        _ => None,
    }
}

/// The op that defines the symbol `name` (a spec constant stays findable after it is lowered to a global: it keeps its `default_value` or its `constituents`).
fn find_symbol(rw: &Rw, name: &str) -> Option<OpId> {
    use dark_lang_common::index::Index as _;
    crate::parser::ir::walk::ops_under(rw.module(), rw.module().root)
        .into_iter()
        .find(|&o| rw.module().op(o).sym_name.is_valid() && rw.module().get_ident(rw.module().op(o).sym_name) == name)
}

fn symbol_of(rw: &Rw, v: &AttrValue) -> Option<String> {
    match v {
        AttrValue::SymbolRef(path, _) => Some(rw.module().get_ident(*path.last()?).to_owned()),
        _ => None,
    }
}

/// What a specialization constant is with its default value: the value of a scalar, or the list of the values of the parts of a composite.
fn spec_value(rw: &Rw, name: &str, depth: u32) -> Option<AttrValue> {
    let op = find_symbol(rw, name)?;
    if let Some(v) = rw.m().attr(op, "default_value") {
        return Some(v.clone());
    }
    if depth > 16 {
        return None;
    }
    let AttrValue::List(items, _) = rw.m().attr(op, "constituents")?.clone() else { return None };
    let parts: Option<Vec<AttrValue>> = items.iter().map(|i| spec_value(rw, &symbol_of(rw, i)?, depth + 1)).collect();
    Some(AttrValue::List(parts?, crate::parser::ir::loc::TokenSpanIndex::INVALID))
}

/// The bytes as the dense value of a `llvm.mlir.global` (none for all zeros).
fn bytes_attr(rw: &Rw, bytes: Vec<u8>) -> Option<crate::parser::ir::ids::AttrId> {
    use crate::parser::ir::attr::DenseData;
    if bytes.iter().all(|&b| b == 0) {
        return None;
    }
    let byte = rw.ctx().intern_type(Type::Integer(8));
    let tensor = rw.ctx().intern_type(Type::Tensor { elem: byte, dims: smallvec::SmallVec::new(), attrs: crate::parser::ir::ids::AttrId::INVALID });
    let count = bytes.len() as u64;
    let blob = rw.ctx().intern_blob(bytes);
    Some(rw.ctx().intern_attr(AttrValue::Dense { ty: tensor, data: DenseData::Packed { kind: crate::parser::ir::attr::ElemKind::Int, bits: 8, count, blob }, span: crate::parser::ir::loc::TokenSpanIndex::INVALID }))
}

/// The op `op` as the `llvm.mlir.global` of a value of type `ty` that starts as `value`.
fn into_global(rw: &mut Rw, op: OpId, ty: TypeId, value: Option<&AttrValue>, constant: bool, drop: &[&str]) -> Option<()> {
    let size = crate::vm::memory::size_of(rw.module(), rw.ctx(), ty).ok()?;
    let initial = match value {
        Some(v) => {
            let mut bytes = vec![0u8; size];
            encode(rw, v, ty, &mut bytes)?;
            bytes_attr(rw, bytes)
        }
        None => None,
    };
    let held = rw.ctx().intern_attr(AttrValue::Type(ty, crate::parser::ir::loc::TokenSpanIndex::INVALID));
    let unit = rw.ctx().intern_attr(AttrValue::Unit(crate::parser::ir::loc::TokenSpanIndex::INVALID));
    rw.modify(op, |m| {
        m.rename("llvm.mlir.global");
        m.set_attr("global_type", held);
        for key in drop {
            m.remove_attr(key);
        }
        if constant {
            m.set_attr("constant", unit);
        }
        if let Some(v) = initial {
            m.set_attr("value", v);
        }
    })
}

/// A name that lives as long as the program (the names of ops and attributes a pattern builds from what it reads).
fn interned(text: &str) -> &'static str {
    static NAMES: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<&'static str>>> = std::sync::OnceLock::new();
    let mut names = NAMES.get_or_init(Default::default).lock().expect("not poisoned");
    if let Some(&n) = names.get(text) {
        return n;
    }
    let leaked: &'static str = Box::leak(text.to_owned().into_boxed_str());
    names.insert(leaked);
    leaked
}

fn string_attr(rw: &Rw, op: OpId, key: &str) -> Option<String> {
    match rw.m().attr(op, key)? {
        AttrValue::Str(s, _) => Some(rw.module().get_string(*s).to_owned()),
        _ => None,
    }
}

/// The module-level symbols: global variables (memory that is in the runtime's data, so that the functions of any module the JIT builds reach one), specialization constants (the
/// same, holding the default value: a host that specializes the module writes the data of that name before it runs) and what reads them.
fn global_patterns(set: &mut PatternSet) {
    set.on("spirv.GlobalVariable").named("spirv-globals").run(|rw, op| {
        if !host_global_class(&string_attr(rw, op, "storage_class")?) {
            return None;
        }
        let ty = type_attr(rw, op, "elem")?;
        let class = string_attr(rw, op, "storage_class")?;
        let value = match rw.m().attr(op, "initializer").cloned() {
            Some(init) => Some(spec_value(rw, &symbol_of(rw, &init)?, 0)?),
            None => None,
        };
        into_global(rw, op, ty, value.as_ref(), class == "UniformConstant", &["elem", "storage_class", "initializer", "bind", "built_in"])
    });
    set.on("spirv.SpecConstant").named("spirv-globals").run(|rw, op| {
        let value = rw.m().attr(op, "default_value")?.clone();
        let ty = match &value {
            AttrValue::Typed { ty, .. } => *ty,
            AttrValue::Bool(..) => rw.ctx().intern_type(Type::Integer(1)),
            _ => return None,
        };
        into_global(rw, op, ty, Some(&value), false, &["spec_id"])
    });
    set.on("spirv.SpecConstantComposite").named("spirv-globals").run(|rw, op| {
        let ty = type_attr(rw, op, "type")?;
        let name = rw.module().get_ident(rw.module().op(op).sym_name).to_owned();
        let value = spec_value(rw, &name, 0)?;
        into_global(rw, op, ty, Some(&value), false, &["type"])
    });
}

/// What reads the module-level symbols (a function's own ops: they need no more than a name).
fn access_patterns(set: &mut PatternSet) {
    set.on("spirv.mlir.addressof").named("spirv-globals").run(|rw, op| {
        if !host_global_class(&string_attr(rw, op, "storage_class")?) {
            return None;
        }
        let ptr = rw.module().value(*rw.results(op).first()?).ty;
        let name = rw.m().attr(op, "variable")?.clone();
        let name = rw.ctx().intern_attr(name);
        rw.replace_with(op, OpSpec::new("llvm.mlir.addressof").result(ptr).attr("global_name", name))
    });
    set.on("spirv.mlir.referenceof").named("spirv-globals").run(|rw, op| {
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        let ptr = rw.ctx().intern_type(Type::Ptr);
        let name = rw.m().attr(op, "spec_const")?.clone();
        let name = rw.ctx().intern_attr(name);
        let at = rw.create_before(op, OpSpec::new("llvm.mlir.addressof").result(ptr).attr("global_name", name));
        let at = rw.results(at)[0];
        rw.replace_with(op, OpSpec::new("llvm.load").operand(at).result(ty))
    });
    // the operation of a specialization constant is computed with the values it has: the op it wraps, where it stands
    set.on("spirv.SpecConstantOperation").named("spirv-globals").run(|rw, op| {
        let operands = operands_of(rw, op);
        if let Some(AttrValue::Str(wrapped, _)) = rw.m().attr(op, "wrapped").cloned() {
            let name = rw.module().get_string(wrapped).to_owned();
            let ty = rw.module().value(*rw.results(op).first()?).ty;
            let mut spec = OpSpec::new(interned(&name)).operands(&operands).result(ty);
            if let Some(AttrValue::Dict(items, _)) = rw.ctx().get_attr(rw.module().op(op).attrs).cloned() {
                for (k, v) in items {
                    let key = rw.module().get_string(k).to_owned();
                    if key != "wrapped" {
                        spec = spec.attr(interned(&key), v);
                    }
                }
            }
            return rw.replace_with(op, spec);
        }
        // written with its region: the op and the `spirv.mlir.yield` that gives its value
        let region = *rw.module().op(op).regions.first()?;
        let entry = *rw.module().region(region).blocks.first()?;
        let body: Vec<OpId> = rw.module().block_ops(entry).collect();
        let (last, rest) = body.split_last()?;
        let value = *operands_of(rw, *last).first()?;
        for &inner in rest {
            rw.move_before(inner, op)?;
        }
        rw.replace(op, &[value])
    });
    set.on("spirv.mlir.yield").named("spirv-globals").run(|_, _| None);
}

pub(super) fn patterns(set: &mut PatternSet) {
    module_patterns(set);
    access_patterns(set);
    set.on("spirv.func").named("spirv-structure").run(|rw, op| rw.modify(op, |m| m.rename("func.func")));
    set.on("spirv.Return").named("spirv-structure").run(|rw, op| rw.replace_with(op, OpSpec::new("func.return")));
    set.on("spirv.ReturnValue").named("spirv-structure").run(|rw, op| {
        let values = operands_of(rw, op);
        rw.replace_with(op, OpSpec::new("func.return").operands(&values))
    });
    set.on("spirv.Unreachable").named("spirv-structure").run(|rw, op| rw.replace_with(op, OpSpec::new("llvm.unreachable")));
    // `Kill` ends the invocation (a fragment shader's discard): here the call that runs it stops, and its caller is told so
    set.on("spirv.Kill").named("spirv-structure").run(|rw, op| {
        let text = rw.module().intern_string("spirv.Kill: the invocation is discarded");
        let msg = rw.ctx().intern_attr(AttrValue::Str(text, crate::parser::ir::loc::TokenSpanIndex::INVALID));
        rw.replace_with(op, OpSpec::new("cf.panic").attr("msg", msg))
    });
    set.on("spirv.Switch").named("spirv-structure").run(|rw, op| rw.modify(op, |m| m.rename("cf.switch")));
    set.on("spirv.CopyMemory").named("spirv-memory").run(|rw, op| {
        let [target, source] = <[ValueId; 2]>::try_from(operands_of(rw, op)).ok()?;
        let ty = type_attr(rw, op, "elem")?;
        let value = rw.create_before(op, OpSpec::new("llvm.load").operand(source).result(ty));
        let value = rw.results(value)[0];
        rw.replace_with(op, OpSpec::new("llvm.store").operands(&[value, target]))
    });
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
        let made = rw.create_before(op, crate::parser::dialects::llvm::build::alloca_bytes(rw.ctx(), bytes, ptr_ty));
        let p = rw.results(made)[0];
        if let Some(&init) = operands_of(rw, op).first() {
            rw.create_before(op, OpSpec::new("llvm.store").operands(&[init, p]));
        }
        rw.replace(op, &[p])
    });
    set.on("spirv.Load").named("spirv-memory").run(|rw, op| {
        let [p] = <[ValueId; 1]>::try_from(operands_of(rw, op)).ok()?;
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        rw.replace_with(op, OpSpec::new("llvm.load").operand(p).result(ty))
    });
    set.on("spirv.Store").named("spirv-memory").run(|rw, op| {
        let [p, v] = <[ValueId; 2]>::try_from(operands_of(rw, op)).ok()?;
        rw.replace_with(op, OpSpec::new("llvm.store").operands(&[v, p]))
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
                    let made = rw.create_before(op, crate::parser::dialects::llvm::build::gep_part(rw.ctx(), rw.module(), current, ty, &[i32::try_from(n).ok()?], ptr_ty));
                    current = rw.results(made)[0];
                    ty = field_ty;
                }
                Type::Array { elem, .. } | Type::Vector { elem, .. } => {
                    let at = {
                        let made = rw.create_before(op, OpSpec::new("arith.index_cast").operand(i).result(index_ty));
                        rw.results(made)[0]
                    };
                    let made = rw.create_before(op, crate::parser::dialects::llvm::build::gep(rw.ctx(), rw.module(), current, at, elem, ptr_ty));
                    current = rw.results(made)[0];
                    ty = elem;
                }
                _ => return None,
            }
        }
        rw.replace(op, &[current])
    });
}
