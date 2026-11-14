//! `async` run in sequence: an `async.execute` is run where it stands (one legal schedule), so a token is `true` (done) and a `!async.value<T>` is the
//! `T` itself; `await` of either is then nothing or the value. That is what these types are here: `!async.token` is an `i1`, `!async.value<T>` is `T`.
//!
//! ```text
//! %t = async.execute { … async.yield }
//! %t, %v = async.execute [%dep] -> !async.value<f32> { %x = … async.yield %x : f32 }
//! async.await %t : !async.token                 %r = async.await %v : !async.value<f32>
//! ```
//!
//! Not here: `async.execute` that names captured operands (`(%a as %b: T)`), groups, `async.func`/`call`/`return` and the runtime and coroutine ops (the
//! coroutine is the compiler's own: `async-coroutine-lowering`).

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
        lowered: &["async.execute", "async.yield", "async.await", "async.create_group", "async.add_to_group", "async.await_all"],
        types: Some((&["async.token", "async.value", "async.group"], builtin)),
    }
}

fn builtin(name: &str, params: &[TypeId], _text: &str) -> Option<Builtin> {
    match name {
        "async.token" => Some(Builtin::New(Type::Integer(1))),
        "async.value" => params.first().map(|t| Builtin::Of(*t)),
        // a group counts the tokens added to it
        "async.group" => Some(Builtin::Cell(Type::Index)),
        _ => None,
    }
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        "async.execute" => {
            if p.at(LBracket) {
                p.operands_in(LBracket, RBracket);
            }
            p.opt_result_types();
            p.region();
            p.opt_attributes();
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
            for n in cx.nodes() {
                match cx.kind(n) {
                    NodeKind::OperandList => deps = Some(n),
                    NodeKind::Region => region = Some(n),
                    NodeKind::ExprList => types = cx.types(n),
                    k if is_type_node(k) => types.push(cx.ty(n)),
                    _ => {}
                }
            }
            if let Some(list) = deps {
                cx.operands(list, Some(i1));
            }
            if let Some(r) = region {
                let r = cx.region(r);
                cx.ensure_terminator(r, "async.yield");
            }
            let mut results = vec![i1];
            results.extend(types);
            cx.results(&results);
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

fn patterns(set: &mut PatternSet) {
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
