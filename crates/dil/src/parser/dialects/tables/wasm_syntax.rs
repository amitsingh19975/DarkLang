//! The custom syntax of `wasmssa` as MLIR's docs write it (`wasmssa.add %a %b : i32`, with no comma between the operands), for the numeric ops and the structure, and the types
//! `!wasmssa<local ref to i32>` (a local: a cell that holds an `i32`). The generic form works as it always did.
//!
//! ```text
//! wasmssa.func @f(%a: !wasmssa<local ref to i32>) -> i32 {
//!   %x = wasmssa.local_get %a : ref to i32
//!   %k = wasmssa.const 1 : i32
//!   %s = wasmssa.add %x %k : i32
//!   wasmssa.return %s : i32
//! }
//! ```

use smallvec::SmallVec;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue,
            dialect::dialect::Builtin,
            flags::OpFlags,
            ids::TypeId,
            op::RegionKind,
            types::{FloatKind, Type, TypeSig},
        },
    },
};

#[derive(Clone, Copy, PartialEq)]
enum Syn {
    Binary,
    Compare,
    Unary,
    Convert,
    Reinterpret,
    ExtendI32,
    Shift,
    ExtendBits,
    Select,
    Const,
    Func,
    ImportFunc,
    Local,
    LocalGet,
    LocalSet,
    LocalTee,
    Global,
    GlobalGet,
    GlobalSet,
    Block,
    If,
    BlockReturn,
    BranchIf,
    Return,
    Call,
    Memory,
    Table,
    ImportGlobal,
    ImportMem,
    ImportTable,
}

fn syn(name: &str) -> Option<Syn> {
    let op = name.strip_prefix("wasmssa.")?;
    Some(match op {
        "add" | "sub" | "mul" | "div" | "div_si" | "div_ui" | "rem_si" | "rem_ui" | "and" | "or" | "xor" | "min" | "max" | "copysign" => Syn::Binary,
        "eq" | "ne" | "lt" | "gt" | "le" | "ge" | "lt_si" | "gt_si" | "le_si" | "ge_si" | "lt_ui" | "gt_ui" | "le_ui" | "ge_ui" | "eqz" => Syn::Compare,
        "abs" | "ceil" | "clz" | "ctz" | "floor" | "nearest" | "neg" | "popcnt" | "sqrt" | "trunc" => Syn::Unary,
        "convert_s" | "convert_u" | "demote" | "promote" | "trunc_si" | "trunc_ui" | "trunc_sat_si" | "trunc_sat_ui" | "wrap" => Syn::Convert,
        "reinterpret" => Syn::Reinterpret,
        "extend_i32_s" | "extend_i32_u" => Syn::ExtendI32,
        "shl" | "shr_s" | "shr_u" | "rotl" | "rotr" => Syn::Shift,
        "extend" => Syn::ExtendBits,
        "select" => Syn::Select,
        "const" => Syn::Const,
        "func" => Syn::Func,
        "import_func" => Syn::ImportFunc,
        "local" => Syn::Local,
        "local_get" => Syn::LocalGet,
        "local_set" => Syn::LocalSet,
        "local_tee" => Syn::LocalTee,
        "global" => Syn::Global,
        "global_get" => Syn::GlobalGet,
        "global_set" => Syn::GlobalSet,
        "block" | "loop" => Syn::Block,
        "if" => Syn::If,
        "block_return" => Syn::BlockReturn,
        "branch_if" => Syn::BranchIf,
        "return" => Syn::Return,
        "call" => Syn::Call,
        "memory" => Syn::Memory,
        "table" => Syn::Table,
        "import_global" => Syn::ImportGlobal,
        "import_mem" => Syn::ImportMem,
        "import_table" => Syn::ImportTable,
        _ => return None,
    })
}

// MARK: Types

/// The scalar of a type written in a local's type (`i32`, `f64`).
fn scalar(text: &str) -> Option<Type> {
    // the words may be spelled with or without spaces between them (`local ref to i32`)
    let text = text.trim().trim_matches(|c| c == '<' || c == '>').trim();
    Some(if text.ends_with("i128") {
        Type::Integer(128)
    } else if text.ends_with("i32") {
        Type::Integer(32)
    } else if text.ends_with("i64") {
        Type::Integer(64)
    } else if text.ends_with("f32") {
        Type::Float(FloatKind::F32)
    } else if text.ends_with("f64") {
        Type::Float(FloatKind::F64)
    } else {
        return None;
    })
}

/// `!wasmssa<local ref to i32>` and `!wasmssa.local<i32>` are a cell holding the value; a limit (`!wasmssa<limit[0:65536]>`) is an integer.
pub(super) fn builtin(name: &str, _params: &[TypeId], text: &str) -> Option<Builtin> {
    match name {
        // a table type (`!wasmssa<tabletype !wasmssa.funcref [2:]>`) is as inert as a limit: nothing in the dialect reads a table
        "wasmssa" if text.contains("limit") || text.contains("tabletype") => Some(Builtin::New(Type::Integer(32))),
        // a reference to a function, or to something of the host: an address
        "wasmssa.funcref" | "wasmssa.externref" => Some(Builtin::New(Type::Ptr)),
        "wasmssa" | "wasmssa.local" => Some(Builtin::Cell(scalar(text)?)),
        _ => None,
    }
}

pub(super) fn parse_type(p: &mut Parser, name: &str, ctx: crate::parser::ir::dialect::dialect::ParseContext) -> CstParserResult {
    if ctx != crate::parser::ir::dialect::dialect::ParseContext::TypeInner || !p.at(LAngle) || !(name == "wasmssa" || name == "wasmssa.local") {
        return CstParserResult::Skip;
    }
    let m = p.start();
    p.bump_any();
    // `local ref to`, `limit[0:65536]`
    while p.at(Identifier) {
        let word = p.cur_text().to_string();
        p.bump_any();
        if word == "limit" {
            while !p.at(RAngle) && !p.at_eof() {
                p.bump_any();
            }
        }
    }
    if !p.at(RAngle) {
        p.ty();
    }
    // `[2:]`, the limits of a table
    while !p.at(RAngle) && !p.at_eof() {
        p.bump_any();
    }
    p.expect(RAngle);
    m.complete(p, NodeKind::AttrDialect);
    CstParserResult::Success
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
            item.complete(p, NodeKind::ParamItem);
        });
    }
    m.complete(p, NodeKind::ParamList);
}

/// `: ref to i32`, or any type.
fn ref_type(p: &mut Parser) {
    if p.expect(Colon) {
        if p.at(Identifier) && p.cur_text() == "ref" {
            p.bump_any();
            p.opt_keyword("to");
        }
        p.ty();
    }
}

/// The visibility of a symbol, as the docs write it: `exported` (public), `nested` (the default) and `mutable` for a global that is imported.
fn visibility(p: &mut Parser) {
    while p.at(Identifier) && matches!(&*p.cur_text(), "exported" | "nested" | "public" | "private" | "mutable") {
        p.bump_any();
    }
}

/// `"foo" from "my_module" as @sym`: what an import is called there and here.
fn import_head(p: &mut Parser) {
    p.attr_value_untyped();
    p.opt_keyword("from");
    p.attr_value_untyped();
    p.opt_keyword("as");
    p.symbol_ref();
}

fn spaced_uses(p: &mut Parser, n: usize) {
    for i in 0..n {
        if i > 0 {
            p.eat(Comma);
        }
        p.value_use();
    }
}

pub(super) fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    let Some(kind) = syn(name) else { return CstParserResult::Skip };
    match kind {
        Syn::Binary => {
            spaced_uses(p, 2);
            p.opt_attr_dict();
            p.colon_type();
        }
        Syn::Compare => {
            spaced_uses(p, if name == "wasmssa.eqz" { 1 } else { 2 });
            p.opt_attr_dict();
            p.colon_type();
            if p.eat(Arrow) {
                p.ty();
            }
        }
        Syn::Unary => {
            p.value_use();
            p.opt_attr_dict();
            p.colon_type();
        }
        Syn::Convert | Syn::Reinterpret => {
            p.value_use();
            p.opt_attr_dict();
            p.colon_type();
            if !p.opt_keyword("to") {
                p.opt_keyword("as");
            }
            p.ty();
        }
        Syn::ExtendI32 => {
            p.value_use();
            p.opt_keyword("to");
            p.ty();
            p.opt_attr_dict();
        }
        Syn::Shift => {
            p.value_use();
            p.opt_keyword("by");
            p.value_use();
            p.opt_keyword("bits");
            p.opt_attr_dict();
            p.colon_type();
        }
        // `16 low bits from %x : i64`
        Syn::ExtendBits => {
            p.attr_value_untyped();
            p.opt_keyword("low");
            p.opt_keyword("bits");
            p.opt_keyword("from");
            p.value_use();
            p.opt_attr_dict();
            p.colon_type();
        }
        Syn::Select => {
            p.value_use();
            p.expect(Comma);
            p.value_use();
            p.expect(Comma);
            p.value_use();
            p.opt_attr_dict();
            p.colon_type();
        }
        Syn::Const => {
            p.attr_value();
            p.opt_attr_dict();
        }
        // wasmssa.func [exported] @f(%a: !wasmssa<local ref to i32>) -> i32 { … }
        Syn::Func => {
            visibility(p);
            p.symbol_ref();
            params(p);
            p.opt_result_types();
            p.opt_attributes();
            if p.at(LBrace) {
                p.region();
            }
        }
        // wasmssa.import_func "foo" from "mod" as @f : (i32) -> i32
        Syn::ImportFunc => {
            import_head(p);
            if p.at(Colon) {
                p.colon_type();
            }
            p.opt_attr_dict();
        }
        // wasmssa.import_global "glob" from "my_module" as @g [nested] [mutable] : i32
        Syn::ImportGlobal => {
            import_head(p);
            visibility(p);
            if p.at(Colon) {
                p.colon_type();
            }
            p.opt_attr_dict();
        }
        // wasmssa.import_mem "mem" from "my_module" as @m [!wasmssa<limit[2:]>] [{limits = …}]
        // wasmssa.import_table "table" from "my_module" as @t [!wasmssa<tabletype !wasmssa.funcref [2:]>] [{type = …}]
        Syn::ImportMem | Syn::ImportTable => {
            import_head(p);
            if p.at(Bang) {
                p.ty();
            }
            p.opt_attr_dict();
        }
        // wasmssa.table [exported] @t !wasmssa<tabletype !wasmssa.funcref [2:]>
        Syn::Table => {
            visibility(p);
            p.symbol_ref();
            if p.at(Bang) {
                p.ty();
            }
            p.opt_attr_dict();
        }
        Syn::Local => {
            p.opt_keyword("of");
            p.opt_keyword("type");
            p.ty();
            p.opt_attr_dict();
        }
        Syn::LocalGet => {
            p.value_use();
            ref_type(p);
            p.opt_attr_dict();
        }
        Syn::LocalSet | Syn::LocalTee => {
            p.value_use();
            ref_type(p);
            p.opt_keyword("to");
            p.value_use();
            if p.expect(Colon) {
                p.ty();
            }
            p.opt_attr_dict();
        }
        // wasmssa.global [exported] @g i32 [mutable] : { … }
        Syn::Global => {
            visibility(p);
            p.symbol_ref();
            p.ty();
            p.opt_keyword("mutable");
            p.eat(Colon);
            p.region();
        }
        Syn::GlobalGet => {
            p.symbol_ref();
            p.opt_attr_dict();
            p.colon_type();
        }
        Syn::GlobalSet => {
            p.symbol_ref();
            p.opt_keyword("to");
            p.value_use();
            p.colon_type();
            p.opt_attr_dict();
        }
        // wasmssa.block [(%a) : i32] : { … } > ^next        wasmssa.if %c [(%a) : i32] : { … } [else { … }] > ^next
        Syn::Block | Syn::If => {
            if kind == Syn::If {
                p.value_use();
            }
            if p.at(LParen) {
                p.operands_in(LParen, RParen);
                p.colon_types();
            }
            p.eat(Colon);
            p.region();
            if kind == Syn::If && p.opt_keyword("else") {
                p.region();
            }
            p.expect(RAngle);
            p.successor();
        }
        Syn::BlockReturn | Syn::Return => {
            p.operands();
            if p.at(Colon) {
                p.colon_types();
            }
        }
        // wasmssa.branch_if %c to level 1 with args(%a : i32) else ^next
        Syn::BranchIf => {
            p.value_use();
            p.opt_keyword("to");
            p.opt_keyword("level");
            p.attr_value_untyped();
            if p.opt_keyword("with") {
                p.opt_keyword("args");
                p.expect(LParen);
                p.operands();
                if p.eat(Colon) {
                    p.types();
                }
                p.expect(RParen);
            }
            p.opt_keyword("else");
            p.successor();
            p.opt_attr_dict();
        }
        // %r = wasmssa.call @f(%a, %b) : (i32, i32) -> i32
        Syn::Call => {
            p.symbol_ref();
            if p.at(LParen) {
                p.operands_in(LParen, RParen);
            }
            p.opt_attr_dict();
            p.colon_type();
        }
        // wasmssa.memory [exported] @m !wasmssa<limit[0:65536]>
        Syn::Memory => {
            visibility(p);
            p.symbol_ref();
            p.ty();
            p.opt_attr_dict();
        }
    }
    CstParserResult::Success
}

// MARK: Conversion

fn is_type_node(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType)
}

/// What a local holds: `memref<i32>` (a cell) is `i32`.
fn contents(cx: &OpConv, ty: TypeId) -> TypeId {
    match cx.type_of(ty) {
        Some(Type::Memref { elem, dims, .. }) if dims.is_empty() => elem,
        _ => ty,
    }
}

fn cell_of(cx: &mut OpConv, elem: TypeId) -> TypeId {
    cx.intern_type(Type::Memref { elem, dims: SmallVec::new(), attrs: crate::parser::ir::ids::AttrId::INVALID })
}

/// The uses written, in order.
fn uses(cx: &mut OpConv) -> Vec<crate::parser::cst::NodeId> {
    let mut found = Vec::new();
    for n in cx.nodes() {
        match cx.kind(n) {
            NodeKind::ValueUse => found.push(n),
            NodeKind::OperandList => found.extend(cx.children(n).into_iter().filter(|&c| cx.kind(c) == NodeKind::ValueUse)),
            _ => {}
        }
    }
    found
}

/// The type nodes written outside a `: …` (after `to`, `->`, `as`).
fn plain_types(cx: &mut OpConv) -> Vec<TypeId> {
    cx.nodes().into_iter().filter(|&n| is_type_node(cx.kind(n))).collect::<Vec<_>>().into_iter().map(|n| cx.ty(n)).collect()
}

fn symbol(cx: &mut OpConv) {
    if let Some(sym) = cx.find(NodeKind::SymboldRef) {
        if let Some(n) = cx.find_in(sym, NodeKind::Name) {
            let text = cx.name_text(n);
            let at = cx.at_node(n);
            cx.set_sym_name_at(&text, at);
            let a = cx.str_attr(&text);
            cx.set_attr("sym_name", a);
        }
    }
}

/// `"foo" from "my_module"`: the two strings of an import, as `importName` and `moduleName`.
fn import_names(cx: &mut OpConv) {
    let strings: Vec<_> = cx.children(cx.node()).into_iter().filter(|&n| cx.kind(n) == NodeKind::AttrValue).collect();
    for (node, key) in strings.into_iter().zip(["importName", "moduleName"]) {
        let a = cx.attr(node);
        cx.set_attr(key, a);
    }
}

fn function(cx: &mut OpConv) {
    symbol(cx);
    cx.add_flags(OpFlags::SYMBOL | OpFlags::ISOLATED_FROM_ABOVE);
    // the parameters are locals in the text, and values in the type of the function (and at its entry: the lowering makes the locals)
    let mut inputs: SmallVec<[TypeId; 1]> = SmallVec::new();
    let mut named: Vec<(String, TypeId)> = Vec::new();
    if let Some(list) = cx.find(NodeKind::ParamList) {
        for item in cx.children(list) {
            if cx.kind(item) != NodeKind::ParamItem {
                continue;
            }
            let written = cx.children(item).into_iter().find(|&n| is_type_node(cx.kind(n))).map(|n| cx.ty(n)).unwrap_or(TypeId::POISON);
            let ty = contents(cx, written);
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
    cx.set_attr("function_type", ty_attr);
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    if let Some(region) = cx.find(NodeKind::Region) {
        cx.region_with(region, RegionKind::SsaCfg, &named);
    }
    cx.results(&[]);
}

fn typed_operands(cx: &mut OpConv, types: &[TypeId]) {
    for (i, u) in uses(cx).into_iter().enumerate() {
        cx.operand(u, types.get(i).copied());
    }
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    let Some(kind) = syn(name) else { return ConvertResult::Skip };
    let i32_ty = cx.intern_type(Type::Integer(32));
    let colon = cx.colon_type();
    let pure_op = !matches!(
        kind,
        Syn::Func | Syn::ImportFunc | Syn::Global | Syn::GlobalSet | Syn::LocalSet | Syn::LocalTee | Syn::Block | Syn::If | Syn::BlockReturn | Syn::BranchIf | Syn::Return | Syn::Call | Syn::Memory | Syn::Table | Syn::ImportGlobal | Syn::ImportMem | Syn::ImportTable | Syn::GlobalGet | Syn::LocalGet | Syn::Local
    );
    if pure_op {
        cx.add_flags(OpFlags::PURE);
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        if !matches!(kind, Syn::Func) {
            cx.attrs_from(dict);
        }
    }
    match kind {
        Syn::Binary | Syn::Unary | Syn::Shift => {
            let t = colon.unwrap_or(TypeId::POISON);
            typed_operands(cx, &[t, t]);
            cx.results(&[t]);
        }
        Syn::Compare => {
            let t = colon.unwrap_or(TypeId::POISON);
            let result = plain_types(cx).last().copied().unwrap_or(i32_ty);
            typed_operands(cx, &[t, t]);
            cx.results(&[result]);
        }
        Syn::Convert | Syn::Reinterpret => {
            let t = colon.unwrap_or(TypeId::POISON);
            let result = plain_types(cx).last().copied().unwrap_or(t);
            typed_operands(cx, &[t]);
            cx.results(&[result]);
        }
        Syn::ExtendI32 => {
            let result = plain_types(cx).last().copied().unwrap_or(i32_ty);
            typed_operands(cx, &[i32_ty]);
            cx.results(&[result]);
        }
        Syn::ExtendBits => {
            let t = colon.unwrap_or(TypeId::POISON);
            if let Some(bits) = cx.children(cx.node()).into_iter().find(|&n| cx.kind(n) == NodeKind::AttrValue) {
                let a = cx.attr(bits);
                cx.set_attr("bitsToTake", a);
            }
            typed_operands(cx, &[t]);
            cx.results(&[t]);
        }
        Syn::Select => {
            let t = colon.unwrap_or(TypeId::POISON);
            // written: the condition, then the two values; the operands are the values, then the condition
            let written = uses(cx);
            if let [c, a, b] = written[..] {
                cx.operand(a, Some(t));
                cx.operand(b, Some(t));
                cx.operand(c, Some(i32_ty));
            }
            cx.results(&[t]);
        }
        Syn::Const => {
            let Some(node) = cx.find(NodeKind::AttrValue) else { return ConvertResult::Success };
            let value = cx.attr(node);
            let ty = match cx.ctx().get_attr(value) {
                Some(AttrValue::Typed { ty, .. }) => Some(*ty),
                _ => None,
            };
            let Some(ty) = ty else {
                let at = cx.at();
                cx.unsupported(at, "a `wasmssa.const` without a type");
                return ConvertResult::Success;
            };
            cx.set_attr("value", value);
            cx.results(&[ty]);
            cx.add_flags(OpFlags::IS_CONST);
        }
        Syn::Func => function(cx),
        Syn::ImportFunc => {
            symbol(cx);
            import_names(cx);
            cx.add_flags(OpFlags::SYMBOL);
            if let Some(t) = colon {
                let a = cx.type_attr(t);
                cx.set_attr("function_type", a);
            }
            cx.results(&[]);
        }
        Syn::ImportGlobal => {
            symbol(cx);
            import_names(cx);
            cx.add_flags(OpFlags::SYMBOL);
            if let Some(t) = colon {
                let a = cx.type_attr(t);
                cx.set_attr("type", a);
            }
            if cx.tokens().iter().any(|&t| cx.token_text(t) == "mutable") {
                let m = cx.intern_attr(AttrValue::Bool(true, crate::parser::ir::loc::TokenSpanIndex::INVALID));
                cx.set_attr("isMutable", m);
            }
            cx.results(&[]);
        }
        // a memory and a table are declared, and the dialect has no instruction that reads or writes one: the type (limits) is kept as an attribute
        Syn::ImportMem | Syn::ImportTable | Syn::Table => {
            symbol(cx);
            if kind != Syn::Table {
                import_names(cx);
            }
            cx.add_flags(OpFlags::SYMBOL);
            if let Some(&t) = plain_types(cx).last() {
                let a = cx.type_attr(t);
                cx.set_attr(if kind == Syn::ImportMem { "limits" } else { "type" }, a);
            }
            cx.results(&[]);
        }
        Syn::Local => {
            let elem = plain_types(cx).last().copied().unwrap_or(TypeId::POISON);
            let a = cx.type_attr(elem);
            cx.set_attr("type", a);
            let cell = cell_of(cx, elem);
            cx.results(&[cell]);
        }
        Syn::LocalGet => {
            let written = plain_types(cx).last().copied().unwrap_or(TypeId::POISON);
            let elem = contents(cx, written);
            typed_operands(cx, &[]);
            cx.results(&[elem]);
        }
        Syn::LocalSet | Syn::LocalTee => {
            let tys = plain_types(cx);
            let value_ty = tys.last().copied().unwrap_or(TypeId::POISON);
            let value_ty = contents(cx, value_ty);
            let written = uses(cx);
            if let [local, value] = written[..] {
                cx.operand(local, None);
                cx.operand(value, Some(value_ty));
            }
            if kind == Syn::LocalTee {
                cx.results(&[value_ty]);
            } else {
                cx.results(&[]);
            }
        }
        Syn::Global => {
            symbol(cx);
            cx.add_flags(OpFlags::SYMBOL | OpFlags::ISOLATED_FROM_ABOVE);
            let ty = plain_types(cx).first().copied().unwrap_or(TypeId::POISON);
            let a = cx.type_attr(ty);
            cx.set_attr("type", a);
            if cx.tokens().iter().any(|&t| cx.token_text(t) == "mutable") {
                let m = cx.intern_attr(AttrValue::Bool(true, crate::parser::ir::loc::TokenSpanIndex::INVALID));
                cx.set_attr("isMutable", m);
            }
            if let Some(region) = cx.find(NodeKind::Region) {
                cx.region_with(region, RegionKind::SsaCfg, &[]);
            }
            cx.results(&[]);
        }
        Syn::GlobalGet => {
            if let Some(sym) = cx.find(NodeKind::SymboldRef) {
                let a = cx.attr(sym);
                cx.set_attr("global", a);
            }
            cx.results(&colon.into_iter().collect::<Vec<_>>());
        }
        Syn::GlobalSet => {
            if let Some(sym) = cx.find(NodeKind::SymboldRef) {
                let a = cx.attr(sym);
                cx.set_attr("global", a);
            }
            typed_operands(cx, &[colon.unwrap_or(TypeId::POISON)]);
            cx.results(&[]);
        }
        Syn::Block | Syn::If => {
            let inputs = cx.colon_types();
            let written = uses(cx);
            let skip = usize::from(kind == Syn::If);
            for (i, &u) in written.iter().enumerate() {
                if i < skip {
                    cx.operand(u, Some(i32_ty));
                } else {
                    cx.operand(u, inputs.get(i - skip).copied());
                }
            }
            for region in cx.find_all(NodeKind::Region) {
                cx.region(region);
            }
            // the block after (`> ^next`) takes what the body returns: it is not a successor with arguments (nothing is passed here), so it is kept as its label
            if let Some(s) = cx.find(NodeKind::Successor) {
                let label = cx.text_of(s).trim().trim_start_matches('^').to_owned();
                let a = cx.str_attr(&label);
                cx.set_attr("target", a);
            }
            cx.results(&[]);
        }
        Syn::BlockReturn | Syn::Return => {
            let types = cx.colon_types();
            typed_operands(cx, &types);
            cx.results(&[]);
        }
        Syn::BranchIf => {
            let written = uses(cx);
            let mut types = Vec::new();
            for n in cx.nodes() {
                if cx.kind(n) == NodeKind::ExprList {
                    types = cx.types(n);
                }
                if is_type_node(cx.kind(n)) {
                    types.push(cx.ty(n));
                }
            }
            for (i, &u) in written.iter().enumerate() {
                if i == 0 {
                    cx.operand(u, Some(i32_ty));
                } else {
                    cx.operand(u, types.get(i - 1).copied());
                }
            }
            if let Some(level) = cx.children(cx.node()).into_iter().find(|&n| cx.kind(n) == NodeKind::AttrValue) {
                let a = cx.attr(level);
                cx.set_attr("exitLevel", a);
            }
            for s in cx.find_all(NodeKind::Successor) {
                cx.successor(s);
            }
            cx.results(&[]);
        }
        Syn::Call => {
            let sig = colon.and_then(|t| match cx.type_of(t) {
                Some(Type::Func(sig)) => Some(sig),
                _ => None,
            });
            let Some(sig) = sig else {
                let at = cx.at();
                cx.unsupported(at, "a call without a function type");
                return ConvertResult::Success;
            };
            if let Some(callee) = cx.find(NodeKind::SymboldRef) {
                let a = cx.attr(callee);
                cx.set_attr("callee", a);
            }
            typed_operands(cx, &sig.inputs);
            cx.results(&sig.outputs);
        }
        Syn::Memory => {
            symbol(cx);
            cx.add_flags(OpFlags::SYMBOL);
            cx.results(&[]);
        }
    }
    ConvertResult::Success
}
