//! `async` run in sequence: an `async.execute` is run where it stands (one legal schedule), so a token is `true` (done) and a `!async.value<T>` is the
//! `T` itself; `await` of either is then nothing or the value. That is what these types are here: `!async.token` is an `i1`, `!async.value<T>` is `T`.
//!
//! ```text
//! %t = async.execute { … async.yield }
//! %t, %v = async.execute [%dep] (%a as %b: f32) -> !async.value<f32> { %x = … async.yield %x : f32 }
//! async.await %t : !async.token                 %r = async.await %v : !async.value<f32>
//! async.func @f(%a: f32) -> !async.token, !async.value<f32> { … async.return %x : f32 }
//! %t, %v = async.call @f(%a) : (f32) -> (!async.token, !async.value<f32>)
//! ```
//!
//! An `async.func` is a `func.func` that returns its values (the operands of `async.return`, which names only the values: a token is not returned, it is `true`
//! where the call is), and `async.call` is a `func.call` of it that gives `true` for each token it is written to return. Groups are counters. The ops of the runtime that make sense in one thread are run (`runtime.add_ref`
//! and `drop_ref` do nothing, `runtime.await` and `set_available` do nothing, `is_error` is false, `num_worker_threads` is 1, `load` is the value,
//! `create_group` and `add_to_group` are the groups'). The coroutine ops that `async-coroutine-lowering` makes of `async.execute` are run in the same schedule, which never leaves the
//! frame: `async.coro.id`, `begin` and `save` are 0 (`!async.coro.id`, `handle` and `state` are `index`), `free`, `end`, `runtime.resume` and `runtime.await_and_resume` do nothing (what is
//! resumed has run), and `async.coro.suspend` branches to its resume block, since what the coroutine awaits is complete. `runtime.create` of a token is `true`; of a value it is
//! `ub.poison` until the `runtime.store` gives it the stored value (a use of the storage before the store in the block of the store is not lowered), and
//! `runtime.set_error` makes the `runtime.is_error` of that token later in the block `true`. A runtime value that is stored on one path and read on another, an error that is
//! set in one block and tested in another, and coroutine ops written in the custom syntax (`async.coro.suspend %s, ^a, ^b, ^c`; the generic form is read) have no lowering.

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue,
            flags::OpFlags,
            dialect::dialect::Builtin,
            ids::{OpId, TypeId, ValueId},
            loc::TokenSpanIndex,
            types::Type,
        },
        rewrite::{OpSpec, PatternSet},
    },
};

use super::Hooks;

pub(super) fn hooks() -> Hooks {
    Hooks {
        parse: Some(parse),
        convert: Some(convert),
        lower: Some(("scf", patterns)),
        exec: None,
        lowered: &[
            "async.execute", "async.yield", "async.await", "async.create_group", "async.add_to_group", "async.await_all", "async.return", "async.call", "async.runtime.add_ref",
            "async.runtime.drop_ref", "async.runtime.await", "async.runtime.set_available", "async.runtime.is_error", "async.runtime.num_worker_threads",
            "async.runtime.load", "async.runtime.create_group", "async.runtime.add_to_group", "async.coro.id", "async.coro.begin", "async.coro.save", "async.coro.free",
            "async.coro.end", "async.coro.suspend", "async.runtime.resume", "async.runtime.await_and_resume", "async.runtime.create", "async.runtime.store",
            "async.runtime.set_error",
        ],
        types: Some((&["async.token", "async.value", "async.group", "async.coro.id", "async.coro.handle", "async.coro.state"], builtin)),
    }
}

fn builtin(name: &str, params: &[TypeId], _text: &str) -> Option<Builtin> {
    match name {
        "async.token" => Some(Builtin::New(Type::Integer(1))),
        "async.value" => params.first().map(|t| Builtin::Of(*t)),
        // a group counts the tokens added to it
        "async.group" => Some(Builtin::Cell(Type::Index)),
        // the coroutine's id, handle and saved state say nothing in a run that never leaves its frame
        "async.coro.id" | "async.coro.handle" | "async.coro.state" => Some(Builtin::New(Type::Index)),
        _ => None,
    }
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        "async.execute" => {
            if p.at(LBracket) {
                p.operands_in(LBracket, RBracket);
            }
            // `(%a as %b: T, …)`: values the body takes in under another name
            if p.at(LParen) {
                let m = p.start();
                p.bump_any();
                p.delimited(RParen, Some(Comma), |p| {
                    let item = p.start();
                    p.value_use();
                    p.expect_kw("as");
                    p.value_def();
                    if p.expect(Colon) {
                        p.ty();
                    }
                    item.complete(p, NodeKind::ParamItem);
                });
                m.complete(p, NodeKind::ParamList);
            }
            p.opt_result_types();
            p.region();
            p.opt_attributes();
        }
        // `async.func @name(%a: T, …) -> !async.token, !async.value<T> { … }`
        "async.func" => {
            p.symbol_ref();
            let m = p.start();
            if p.expect(LParen) {
                p.delimited(RParen, Some(Comma), |p| {
                    let item = p.start();
                    p.value_def();
                    if p.expect(Colon) {
                        p.ty();
                    }
                    item.complete(p, NodeKind::ParamItem);
                });
            }
            m.complete(p, NodeKind::ParamList);
            if p.eat(Arrow) {
                let m = p.start();
                p.types();
                m.complete(p, NodeKind::Field);
            }
            p.opt_attributes();
            p.region();
        }
        // `%r = async.call @f(%a, %b) : (f32, f32) -> !async.value<f32>`
        "async.call" => {
            p.symbol_ref();
            p.operands_in(LParen, RParen);
            p.opt_attr_dict();
            p.colon_type();
        }
        "async.return" => {
            p.operands();
            p.opt_attr_dict();
            if p.at(Colon) {
                p.colon_types();
            }
        }
        "async.runtime.add_ref" | "async.runtime.drop_ref" | "async.runtime.await" | "async.runtime.set_available" | "async.runtime.is_error" | "async.runtime.load"
        | "async.runtime.num_worker_threads" | "async.runtime.create_group" | "async.runtime.add_to_group" => {
            p.operands();
            if p.opt_keyword("count") {
                p.expect(Eq);
                p.attr_value();
            }
            p.opt_attr_dict();
            if p.at(Colon) {
                p.colon_type();
            }
        }
        "async.yield" => {
            p.operands();
            if p.at(Colon) {
                p.colon_types();
            }
        }
        "async.await" | "async.await_all" => {
            p.value_use();
            p.opt_attr_dict();
            if p.at(Colon) {
                p.colon_type();
            }
        }
        "async.create_group" => {
            p.value_use();
            p.opt_attr_dict();
            p.colon_type();
        }
        // `%rank = async.add_to_group %token, %group : !async.token`
        "async.add_to_group" => {
            p.operands();
            p.opt_attr_dict();
            p.colon_type();
        }
        _ => return CstParserResult::Skip,
    }
    CstParserResult::Success
}

fn is_type_node(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType)
}

fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    let i1 = cx.intern_type(Type::Integer(1));
    match name {
        "async.execute" => {
            let mut types = Vec::new();
            let mut region = None;
            let mut deps = None;
            let mut captured = None;
            for n in cx.nodes() {
                match cx.kind(n) {
                    NodeKind::OperandList => deps = Some(n),
                    NodeKind::ParamList => captured = Some(n),
                    NodeKind::Region => region = Some(n),
                    NodeKind::ExprList => types = cx.types(n),
                    k if is_type_node(k) => types.push(cx.ty(n)),
                    _ => {}
                }
            }
            if let Some(list) = deps {
                cx.operands(list, Some(i1));
            }
            // what the body takes in: the operands, and the names they have inside
            let mut entry: Vec<(String, TypeId)> = Vec::new();
            if let Some(list) = captured {
                for item in cx.children(list) {
                    if cx.kind(item) != NodeKind::ParamItem {
                        continue;
                    }
                    let parts = cx.children(item);
                    let ty = parts.iter().copied().find(|&n| is_type_node(cx.kind(n))).map(|n| cx.ty(n));
                    if let Some(u) = cx.find_in(item, NodeKind::ValueUse) {
                        cx.operand(u, ty);
                    }
                    if let (Some(def), Some(ty)) = (cx.find_in(item, NodeKind::ValueDef), ty) {
                        let name: String = cx.tokens_of(def).iter().skip(1).map(|&t| cx.token_text(t)).collect();
                        entry.push((name, ty));
                    }
                }
            }
            if let Some(r) = region {
                let r = cx.region_with(r, crate::parser::ir::op::RegionKind::SsaCfg, &entry);
                cx.ensure_terminator(r, "async.yield");
            }
            let mut results = vec![i1];
            results.extend(types);
            cx.results(&results);
        }
        "async.call" => {
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            let sig = cx.colon_type().and_then(|t| cx.type_of(t));
            let Some(Type::Func(sig)) = sig else {
                let at = cx.at();
                cx.unsupported(at, "an `async.call` without `: (inputs) -> results`");
                return ConvertResult::Success;
            };
            if let Some(callee) = cx.find(NodeKind::SymboldRef) {
                let callee = cx.attr(callee);
                cx.set_attr("callee", callee);
            }
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (k, u) in uses.into_iter().enumerate() {
                    cx.operand(u, sig.inputs.get(k).copied());
                }
            }
            cx.results(&sig.outputs);
            // which of the results are tokens: they are not returned by the function
            let written = cx.find(NodeKind::TypeSign).map(|n| cx.text_of(n)).unwrap_or_default();
            let tail = written.split_once("->").map_or("", |(_, t)| t).trim().trim_start_matches('(').trim_end_matches(')').to_owned();
            let mut flags = String::new();
            let mut depth = 0i32;
            let mut piece = String::new();
            for c in tail.chars().chain(std::iter::once(',')) {
                match c {
                    '<' => depth += 1,
                    '>' => depth -= 1,
                    _ => {}
                }
                if c == ',' && depth == 0 {
                    flags.push(if piece.contains("async.token") { '1' } else { '0' });
                    piece.clear();
                } else {
                    piece.push(c);
                }
            }
            let marks = cx.str_attr(&flags);
            cx.set_attr("tokens", marks);
        }
        "async.func" => {
            let Some(sym) = cx.find(NodeKind::SymboldRef) else { return ConvertResult::Success };
            let Some(name_node) = cx.find_in(sym, NodeKind::Name) else { return ConvertResult::Success };
            let sym_name = cx.name_text(name_node);
            let at = cx.at_node(name_node);
            cx.set_sym_name_at(&sym_name, at);
            let sym_attr = cx.str_attr(&sym_name);
            let mut inputs: smallvec::SmallVec<[TypeId; 1]> = smallvec::SmallVec::new();
            let mut named: Vec<(String, TypeId)> = Vec::new();
            if let Some(list) = cx.find(NodeKind::ParamList) {
                for item in cx.children(list) {
                    if cx.kind(item) != NodeKind::ParamItem {
                        continue;
                    }
                    let parts = cx.children(item);
                    let ty = parts.iter().copied().find(|&n| is_type_node(cx.kind(n))).map(|n| cx.ty(n)).unwrap_or(TypeId::POISON);
                    inputs.push(ty);
                    if let Some(def) = cx.find_in(item, NodeKind::ValueDef) {
                        let pname: String = cx.tokens_of(def).iter().skip(1).map(|&t| cx.token_text(t)).collect();
                        named.push((pname, ty));
                    }
                }
            }
            // the results as written: a token is `true` when it returns, a value is an operand of `async.return`
            let mut outputs: smallvec::SmallVec<[TypeId; 1]> = smallvec::SmallVec::new();
            let mut tokens = String::new();
            if let Some(f) = cx.find(NodeKind::Field) {
                for list in cx.children(f) {
                    if cx.kind(list) == NodeKind::ExprList {
                        let types = cx.children(list);
                        let texts: Vec<String> = types.iter().map(|&n| cx.text_of(n)).collect();
                        let tys = cx.types(list);
                        for (k, t) in tys.into_iter().enumerate() {
                            let token = texts.get(k).is_some_and(|x| x.contains("async.token"));
                            if !token {
                                outputs.push(t);
                            }
                            tokens.push(if token { '1' } else { '0' });
                        }
                    } else if is_type_node(cx.kind(list)) {
                        // a single result is the type itself
                        let text = cx.text_of(list);
                        let token = text.contains("async.token");
                        let t = cx.ty(list);
                        if !token {
                            outputs.push(t);
                        }
                        tokens.push(if token { '1' } else { '0' });
                    }
                }
            }
            let func_ty = cx.intern_type(Type::Func(crate::parser::ir::types::TypeSig { inputs, outputs }));
            let ty_attr = cx.type_attr(func_ty);
            cx.set_attrs(&[("sym_name", sym_attr), ("function_type", ty_attr)]);
            let tokens = cx.str_attr(&tokens);
            cx.set_attr("async_tokens", tokens);
            if let Some(region) = cx.find(NodeKind::Region) {
                let r = cx.region_with(region, crate::parser::ir::op::RegionKind::SsaCfg, &named);
                cx.ensure_terminator(r, "async.return");
            }
            cx.results(&[]);
            cx.rename("func.func");
            return ConvertResult::Success;
        }
        "async.return" => {
            let mut types = Vec::new();
            let mut list = None;
            for n in cx.nodes() {
                match cx.kind(n) {
                    NodeKind::OperandList => list = Some(n),
                    NodeKind::TypeSign => {
                        if let Some(l) = cx.find_in(n, NodeKind::ExprList) {
                            types = cx.types(l);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(list) = list {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (k, u) in uses.into_iter().enumerate() {
                    cx.operand(u, types.get(k).copied());
                }
            }
            cx.results(&[]);
            cx.add_flags(OpFlags::TERMINATOR);
        }
        "async.runtime.add_ref" | "async.runtime.drop_ref" | "async.runtime.await" | "async.runtime.set_available" | "async.runtime.is_error" | "async.runtime.load"
        | "async.runtime.num_worker_threads" | "async.runtime.create_group" | "async.runtime.add_to_group" => {
            let ty = cx.colon_type();
            let index = cx.intern_type(Type::Index);
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (k, u) in uses.into_iter().enumerate() {
                    let want = match name {
                        "async.runtime.create_group" => Some(index),
                        // a token or a value, then the group
                        "async.runtime.add_to_group" => if k == 0 { ty } else { None },
                        _ => ty,
                    };
                    cx.operand(u, want);
                }
            }
            let group = |cx: &mut OpConv<'_, '_>| cx.intern_type(Type::Memref { elem: index, dims: smallvec::SmallVec::new(), attrs: crate::parser::ir::ids::AttrId::INVALID });
            match name {
                "async.runtime.is_error" => cx.results(&[i1]),
                "async.runtime.num_worker_threads" | "async.runtime.add_to_group" => cx.results(&[index]),
                "async.runtime.create_group" => {
                    let g = group(cx);
                    cx.results(&[g]);
                }
                // the value a runtime value holds is the value
                "async.runtime.load" => cx.results(&[ty.unwrap_or(index)]),
                _ => cx.results(&[]),
            }
        }
        "async.yield" => {
            let mut types = Vec::new();
            let mut list = None;
            for n in cx.nodes() {
                match cx.kind(n) {
                    NodeKind::OperandList => list = Some(n),
                    NodeKind::ExprList => types = cx.types(n),
                    k if is_type_node(k) => types.push(cx.ty(n)),
                    _ => {}
                }
            }
            if let Some(list) = list {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (i, u) in uses.into_iter().enumerate() {
                    cx.operand(u, types.get(i).copied());
                }
            }
            cx.results(&[]);
            cx.add_flags(OpFlags::TERMINATOR);
        }
        "async.await" => {
            let written = cx.nodes().into_iter().any(|n| is_type_node(cx.kind(n)) && cx.text_of(n).contains("token"));
            let ty = cx.colon_type();
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                cx.operand(u, ty);
            }
            // an `!async.token` has nothing to give
            match (written, ty) {
                (true, _) => cx.results(&[]),
                (false, Some(t)) => cx.results(&[t]),
                _ => cx.results(&[]),
            }
        }
        "async.create_group" => {
            let index = cx.intern_type(Type::Index);
            let cell = cx.intern_type(Type::Memref { elem: index, dims: smallvec::SmallVec::new(), attrs: crate::parser::ir::ids::AttrId::INVALID });
            let _ = cx.colon_type();
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                cx.operand(u, Some(index));
            }
            cx.results(&[cell]);
        }
        "async.add_to_group" => {
            let index = cx.intern_type(Type::Index);
            let cell = cx.intern_type(Type::Memref { elem: index, dims: smallvec::SmallVec::new(), attrs: crate::parser::ir::ids::AttrId::INVALID });
            let _ = cx.colon_type();
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (i, u) in uses.into_iter().enumerate() {
                    cx.operand(u, Some(if i == 0 { i1 } else { cell }));
                }
            }
            cx.results(&[index]);
        }
        "async.await_all" => {
            let index = cx.intern_type(Type::Index);
            let cell = cx.intern_type(Type::Memref { elem: index, dims: smallvec::SmallVec::new(), attrs: crate::parser::ir::ids::AttrId::INVALID });
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                cx.operand(u, Some(cell));
            }
            cx.results(&[]);
        }
        _ => return ConvertResult::Skip,
    }
    ConvertResult::Success
}

/// The coroutine ops and the runtime ops that go with them, in the one legal schedule that never leaves the frame: nothing that is awaited is still to come, so a
/// coroutine that suspends is resumed at once (`async.coro.suspend` branches to its resume block), and what is scheduled or resumed has run.
fn coroutines(set: &mut PatternSet) {
    for name in ["async.coro.id", "async.coro.begin", "async.coro.save"] {
        set.on(name).named("async-coroutine").run(|rw, op| {
            let ty = rw.module().value(*rw.results(op).first()?).ty;
            let id = rw.module().intern_int(0);
            let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
            let zero = rw.constant(op, typed, ty);
            rw.replace(op, &[zero])
        });
    }
    for name in ["async.coro.free", "async.coro.end", "async.runtime.resume", "async.runtime.await_and_resume"] {
        set.on(name).named("async-coroutine").run(|rw, op| rw.erase(op));
    }
    // `suspend %state, ^suspend, ^resume, ^cleanup`: the resume block
    set.on("async.coro.suspend").named("async-coroutine").run(|rw, op| {
        let resume = rw.module().op(op).successors.get(1)?.block;
        rw.replace_with(op, OpSpec::new("cf.br").successor(resume, &[]))
    });
    // a token made by the runtime is complete; a value is not known until `store` gives it (see below)
    set.on("async.runtime.create").named("async-coroutine").run(|rw, op| {
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        if ty == rw.ctx().intern_type(Type::Integer(1)) {
            let inner = rw.ctx().intern_attr(AttrValue::Bool(true, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
            let done = rw.constant(op, typed, ty);
            return rw.replace(op, &[done]);
        }
        rw.replace_with(op, OpSpec::new("ub.poison").result(ty))
    });
    // `store %v, %storage`: a value is the `T` itself here, so what the storage is later read as is `%v`. The storage was just made, so a use of it that is
    // in the block of the store has to come after it; a use in another block is taken to be reached after the store (a program that reads it first reads nothing)
    set.on("async.runtime.store").named("async-coroutine").run(|rw, op| {
        let [value, storage] = rw.operands::<2>(op)?;
        let made = rw.m().defining_op(storage)?;
        if rw.m().name(made) != "ub.poison" {
            return None;
        }
        let mut before = std::collections::HashSet::new();
        let mut at = rw.module().op(op).prev;
        while at.is_valid() {
            before.insert(at);
            at = rw.module().op(at).prev;
        }
        if rw.user_ops(storage).into_iter().any(|u| before.contains(&u)) {
            return None;
        }
        rw.replace_all_uses(storage, value);
        rw.erase(op)
    });
    // a token that was set to an error stays one for the `is_error` that follows it in the block; `set_error` is that and nothing else
    set.on("async.runtime.set_error").named("async-coroutine").run(|rw, op| {
        let [token] = rw.operands::<1>(op)?;
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let mut at = rw.module().op(op).next;
        while at.is_valid() {
            let next = rw.module().op(at).next;
            if rw.m().name(at) == "async.runtime.is_error" && rw.module().op(at).operands.first().is_some_and(|u| u.value == token) {
                let inner = rw.ctx().intern_attr(AttrValue::Bool(true, TokenSpanIndex::INVALID));
                let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i1, span: TokenSpanIndex::INVALID });
                let yes = rw.constant(at, typed, i1);
                rw.replace(at, &[yes])?;
            }
            at = next;
        }
        rw.erase(op)
    });
}

fn patterns(set: &mut PatternSet) {
    coroutines(set);
    set.on("async.yield").named("async-yield").run(|rw, op| {
        let values: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        rw.replace_with(op, OpSpec::new("scf.yield").operands(&values))
    });
    set.on("async.await").named("async-await").run(|rw, op| {
        let operands = rw.module().op(op).operands.iter().map(|u| u.value).collect::<Vec<_>>();
        match (rw.results(op).len(), operands.first()) {
            (0, _) => rw.erase(op),
            (_, Some(&v)) => rw.replace(op, &[v]),
            _ => None,
        }
    });
    // a group is a counter of the tokens added to it, in a buffer
    set.on("async.create_group").named("async-group").run(|rw, op| {
        let cell = rw.module().value(*rw.results(op).first()?).ty;
        let index = rw.ctx().intern_type(Type::Index);
        let made = rw.create_before(op, OpSpec::new("memref.alloca").result(cell));
        let buffer = rw.results(made)[0];
        let id = rw.module().intern_int(0);
        let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
        let zero = rw.constant(op, typed, index);
        rw.create_before(op, OpSpec::new("memref.store").operands(&[zero, buffer]));
        rw.replace(op, &[buffer])
    });
    set.on("async.add_to_group").named("async-group").run(|rw, op| {
        let operands = rw.module().op(op).operands.iter().map(|u| u.value).collect::<Vec<_>>();
        let group = *operands.get(1)?;
        let index = rw.ctx().intern_type(Type::Index);
        let old = rw.create_before(op, OpSpec::new("memref.load").operand(group).result(index));
        let old = rw.results(old)[0];
        let id = rw.module().intern_int(1);
        let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
        let one = rw.constant(op, typed, index);
        let next = rw.create_before(op, OpSpec::new("arith.addi").operands(&[old, one]).result(index));
        let next = rw.results(next)[0];
        rw.create_before(op, OpSpec::new("memref.store").operands(&[next, group]));
        rw.replace(op, &[old])
    });
    set.on("async.await_all").named("async-group").run(|rw, op| rw.erase(op));
    // `async.return` returns the values: the tokens are not returned
    set.on("async.return").named("async-func").run(|rw, op| {
        let values: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        rw.replace_with(op, OpSpec::new("func.return").operands(&values))
    });
    // a call of the function: its values, and `true` for each token
    set.on("async.call").named("async-func").run(|rw, op| {
        let callee = rw.m().attr(op, "callee")?.clone();
        let tokens = match rw.m().attr(op, "tokens") {
            Some(AttrValue::Str(id, _)) => rw.module().get_string(*id).to_owned(),
            _ => return None,
        };
        let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        let results = rw.results(op).to_vec();
        let mut spec = OpSpec::new("func.call").operands(&operands);
        let callee = rw.ctx().intern_attr(callee);
        spec = spec.attr("callee", callee);
        for (k, c) in tokens.chars().enumerate() {
            if c != '1' {
                spec = spec.result(rw.module().value(*results.get(k)?).ty);
            }
        }
        let call = rw.create_before(op, spec);
        let returned = rw.results(call).to_vec();
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let mut next = returned.into_iter();
        let mut all = Vec::new();
        for c in tokens.chars() {
            if c == '1' {
                let inner = rw.ctx().intern_attr(AttrValue::Bool(true, TokenSpanIndex::INVALID));
                let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i1, span: TokenSpanIndex::INVALID });
                all.push(rw.constant(op, typed, i1));
            } else {
                all.push(next.next()?);
            }
        }
        rw.replace(op, &all)
    });
    for name in ["async.runtime.add_ref", "async.runtime.drop_ref", "async.runtime.await", "async.runtime.set_available"] {
        set.on(name).named("async-runtime").run(|rw, op| rw.erase(op));
    }
    set.on("async.runtime.is_error").named("async-runtime").run(|rw, op| {
        // an error set before it in the block is the answer, which `set_error` gives when it is lowered
        let token = rw.module().op(op).operands.first()?.value;
        let mut before = rw.module().op(op).prev;
        while before.is_valid() {
            if rw.m().name(before) == "async.runtime.set_error" && rw.module().op(before).operands.first().is_some_and(|u| u.value == token) {
                return crate::parser::rewrite::no_match();
            }
            before = rw.module().op(before).prev;
        }
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let inner = rw.ctx().intern_attr(AttrValue::Bool(false, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i1, span: TokenSpanIndex::INVALID });
        let no = rw.constant(op, typed, i1);
        rw.replace(op, &[no])
    });
    set.on("async.runtime.num_worker_threads").named("async-runtime").run(|rw, op| {
        let index = rw.ctx().intern_type(Type::Index);
        let id = rw.module().intern_int(1);
        let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
        let one = rw.constant(op, typed, index);
        rw.replace(op, &[one])
    });
    set.on("async.runtime.load").named("async-runtime").run(|rw, op| {
        let [v] = rw.operands::<1>(op)?;
        rw.replace(op, &[v])
    });
    set.on("async.runtime.create_group").named("async-group").run(|rw, op| {
        let cell = rw.module().value(*rw.results(op).first()?).ty;
        let index = rw.ctx().intern_type(Type::Index);
        let made = rw.create_before(op, OpSpec::new("memref.alloca").result(cell));
        let buffer = rw.results(made)[0];
        let id = rw.module().intern_int(0);
        let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
        let zero = rw.constant(op, typed, index);
        rw.create_before(op, OpSpec::new("memref.store").operands(&[zero, buffer]));
        rw.replace(op, &[buffer])
    });
    set.on("async.runtime.add_to_group").named("async-group").run(|rw, op| {
        let operands = rw.module().op(op).operands.iter().map(|u| u.value).collect::<Vec<_>>();
        let group = *operands.get(1)?;
        let index = rw.ctx().intern_type(Type::Index);
        let old = rw.create_before(op, OpSpec::new("memref.load").operand(group).result(index));
        let old = rw.results(old)[0];
        let id = rw.module().intern_int(1);
        let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
        let one = rw.constant(op, typed, index);
        let next = rw.create_before(op, OpSpec::new("arith.addi").operands(&[old, one]).result(index));
        let next = rw.results(next)[0];
        rw.create_before(op, OpSpec::new("memref.store").operands(&[next, group]));
        rw.replace(op, &[old])
    });
    set.on("async.execute").named("async-execute").run(|rw, op| {
        if rw.module().op(op).regions.len() != 1 {
            return None;
        }
        let results = rw.results(op);
        let values: Vec<TypeId> = results.iter().skip(1).map(|&r| rw.module().value(r).ty).collect();
        let mut spec = OpSpec::new("scf.execute_region");
        for t in &values {
            spec = spec.result(*t);
        }
        // the operands the body takes in under other names (`(%a as %b: T)`) come after the dependencies: the body, of one block, is then written where the op stands
        let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        let body = rw.module().op(op).regions[0];
        if let Some(&entry) = rw.blocks_of(body).first().filter(|&&b| !rw.block_args(b).is_empty()) {
            let args = rw.block_args(entry).to_vec();
            let first = operands.len().checked_sub(args.len())?;
            for (k, &a) in args.iter().enumerate() {
                rw.replace_all_uses(a, operands[first + k]);
            }
            let ops: Vec<OpId> = rw.module().block_ops(entry).collect();
            let (last, rest) = ops.split_last()?;
            for &o in rest {
                rw.move_before(o, op);
            }
            let yielded: Vec<ValueId> = rw.module().op(*last).operands.iter().map(|u| u.value).collect();
            let i1 = rw.ctx().intern_type(Type::Integer(1));
            let inner = rw.ctx().intern_attr(AttrValue::Bool(true, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i1, span: TokenSpanIndex::INVALID });
            let done = rw.constant(op, typed, i1);
            let mut all = vec![done];
            all.extend(yielded);
            return rw.replace(op, &all);
        }
        let region = rw.create_before(op, spec);
        let adopted = rw.adopt_region(region, op, 0)?;
        // the body ends in `scf.yield` before the region is lowered further: a rewrite that comes first must find a whole `scf.execute_region`
        for block in rw.blocks_of(adopted) {
            if let Some(term) = rw.terminator(block).filter(|&t| rw.module().get_string(rw.module().op(t).name) == "async.yield") {
                let values: Vec<ValueId> = rw.module().op(term).operands.iter().map(|u| u.value).collect();
                rw.replace_with(term, OpSpec::new("scf.yield").operands(&values))?;
            }
        }
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let done = {
            let inner = rw.ctx().intern_attr(AttrValue::Bool(true, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i1, span: TokenSpanIndex::INVALID });
            rw.constant(op, typed, i1)
        };
        let mut all = vec![done];
        all.extend(rw.results(region));
        let _: OpId = region;
        rw.replace(op, &all)
    });
}
