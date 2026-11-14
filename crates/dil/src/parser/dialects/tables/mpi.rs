//! `mpi` with one process: the communicator is `i32`, so is a result code (`!mpi.retval`, 0 is success) and a request; the world has one rank, so
//! `comm_rank` is 0 and `comm_size` 1, a collective (`allreduce`, `allgather`, `reduce_scatter_block`) is a copy from the send buffer to the receive buffer,
//! and `init`, `finalize`, `barrier` and `wait` do nothing. `send`, `recv`, `isend`, `irecv` and `comm_split` need another rank and are known, not run.
//!
//! ```text
//! %c = mpi.comm_world : !mpi.comm
//! %rc, %rank = mpi.comm_rank(%c) : !mpi.retval, i32
//! mpi.allreduce(%send, %recv, MPI_SUM, %c) : memref<4xf32>, memref<4xf32> -> !mpi.retval
//! ```

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue,
            dialect::dialect::Builtin,
            flags::OpFlags,
            ids::{TypeId, ValueId},
            loc::TokenSpanIndex,
            types::Type,
        },
        rewrite::{OpSpec, PatternSet},
    },
};

use super::Hooks;

const OPS: &[&str] = &[
    "mpi.init",
    "mpi.finalize",
    "mpi.barrier",
    "mpi.wait",
    "mpi.comm_world",
    "mpi.comm_rank",
    "mpi.comm_size",
    "mpi.allreduce",
    "mpi.allgather",
    "mpi.reduce_scatter_block",
];

pub(super) fn hooks() -> Hooks {
    Hooks {
        parse: Some(parse),
        convert: Some(convert),
        lower: Some(("memref", patterns)),
        exec: None,
        lowered: OPS,
        types: Some((&["mpi.comm", "mpi.retval", "mpi.request"], |_, _, _| Some(Builtin::New(Type::Integer(32))))),
    }
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    if !OPS.contains(&name) {
        return CstParserResult::Skip;
    }
    if p.at(LParen) {
        // `(%a, %b, MPI_SUM, %c)`: the reduction word is not a value
        let m = p.start();
        p.bump_any();
        loop {
            if p.at(RParen) || p.at_eof() {
                break;
            }
            if p.at(Identifier) {
                p.bump_any();
            } else {
                p.value_use();
            }
            if !p.eat(Comma) {
                break;
            }
        }
        p.expect(RParen);
        m.complete(p, NodeKind::OperandList);
    }
    p.opt_attr_dict();
    if p.at(Colon) {
        p.colon_types();
    }
    if p.eat(Arrow) {
        let m = p.start();
        p.types();
        m.complete(p, NodeKind::Field);
    }
    CstParserResult::Success
}

fn is_type_node(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType)
}

fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    let i32t = cx.intern_type(Type::Integer(32));
    let (mut inputs, mut written): (Vec<TypeId>, Vec<TypeId>) = (Vec::new(), Vec::new());
    for n in cx.nodes() {
        match cx.kind(n) {
            NodeKind::Field => {
                let inner: Vec<_> = cx.children(n).into_iter().collect();
                for c in inner {
                    if cx.kind(c) == NodeKind::ExprList {
                        written.extend(cx.types(c));
                    } else if is_type_node(cx.kind(c)) {
                        written.push(cx.ty(c));
                    }
                }
            }
            NodeKind::ExprList => inputs = cx.types(n),
            _ => {}
        }
    }
    if inputs.is_empty() {
        inputs = cx.colon_types();
    }
    if let Some(list) = cx.find(NodeKind::OperandList) {
        let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
        let buffers = matches!(name, "mpi.allreduce" | "mpi.allgather" | "mpi.reduce_scatter_block");
        for (i, u) in uses.into_iter().enumerate() {
            let want = if buffers && i < 2 { inputs.get(i).copied() } else { Some(i32t) };
            cx.operand(u, want);
        }
    }
    // results: `comm_world`, `comm_rank` and `comm_size` write theirs before the `->`; the others only when a result is named
    let results: Vec<TypeId> = match name {
        "mpi.comm_world" => vec![i32t],
        "mpi.comm_rank" | "mpi.comm_size" => vec![i32t, i32t],
        _ if !written.is_empty() || (matches!(name, "mpi.init" | "mpi.finalize") && !inputs.is_empty()) => vec![i32t],
        _ => Vec::new(),
    };
    cx.results(&results);
    cx.add_flags(OpFlags::empty());
    ConvertResult::Success
}

fn patterns(set: &mut PatternSet) {
    fn zero_or_one(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, op: crate::parser::ir::ids::OpId, values: &[i64]) -> Option<()> {
        let i32t = rw.ctx().intern_type(Type::Integer(32));
        let mut made: Vec<ValueId> = Vec::new();
        for &n in values {
            let id = rw.module().intern_int(i128::from(n));
            let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i32t, span: TokenSpanIndex::INVALID });
            made.push(rw.constant(op, typed, i32t));
        }
        if rw.results(op).is_empty() {
            return rw.erase(op);
        }
        rw.replace(op, &made)
    }
    set.on("mpi.comm_world").named("mpi-one-process").run(|rw, op| zero_or_one(rw, op, &[0]));
    set.on("mpi.comm_rank").named("mpi-one-process").run(|rw, op| zero_or_one(rw, op, &[0, 0]));
    set.on("mpi.comm_size").named("mpi-one-process").run(|rw, op| zero_or_one(rw, op, &[0, 1]));
    for name in ["mpi.init", "mpi.finalize", "mpi.barrier", "mpi.wait"] {
        set.on(name).named("mpi-one-process").run(|rw, op| zero_or_one(rw, op, &[0]));
    }
    for name in ["mpi.allreduce", "mpi.allgather", "mpi.reduce_scatter_block"] {
        set.on(name).named("mpi-one-process").run(|rw, op| {
            let values: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
            let (send, recv) = (*values.first()?, *values.get(1)?);
            rw.create_before(op, OpSpec::new("memref.copy").operands(&[send, recv]));
            zero_or_one(rw, op, &[0])
        });
    }
}
