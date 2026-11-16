//! `mpi` with one process: the communicator is `i32`, so is a result code (`!mpi.retval`, 0 is success) and a request; the world has one rank, so
//! `comm_rank` is 0 and `comm_size` 1, a collective (`allreduce`, `allgather`, `reduce_scatter_block`) is a copy from the send buffer to the receive buffer,
//! and `init`, `finalize`, `barrier` and `wait` do nothing. A message can only go to rank 0, to itself: `send` and `isend` put a copy of the buffer where `recv` and
//! `irecv` take it from, so each `recv` is paired (at lowering) with the nearest earlier unreceived `send` of the same block whose tag is the same value or the same
//! constant, the copy is made where the send stands (the buffer may change afterwards), and a `send` nobody receives is dropped. An `irecv` that comes before its `isend` is
//! paired with the first later send that matches it, the copy being made where that send stands, which is a schedule MPI allows (the buffer is not read before the `wait`); an
//! `irecv` whose `wait` comes before the send is not paired, since it would wait for ever. A blocking `recv` with no send before it in its block has no meaning in one
//! process either: the only process is the one that is waiting, so no send can ever happen, and it is known, not lowered (a message that crosses blocks, such as a send in
//! a loop body and its receive after it, is not paired for the same reason: the pairing is by position in one block). `comm_split` gives the one-rank communicator again, `error_class` is the class of a
//! code (the code), and `retval_check %rc = MPI_SUCCESS` compares the code with the class number.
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
    "mpi.send",
    "mpi.recv",
    "mpi.isend",
    "mpi.irecv",
    "mpi.comm_split",
    "mpi.error_class",
    "mpi.retval_check",
];

/// The error classes by number.
const CLASSES: &[&str] = &[
    "MPI_SUCCESS", "MPI_ERR_ACCESS", "MPI_ERR_AMODE", "MPI_ERR_ARG", "MPI_ERR_ASSERT", "MPI_ERR_BAD_FILE", "MPI_ERR_BASE", "MPI_ERR_BUFFER", "MPI_ERR_COMM",
    "MPI_ERR_CONVERSION", "MPI_ERR_COUNT", "MPI_ERR_DIMS", "MPI_ERR_DISP", "MPI_ERR_DUP_DATAREP", "MPI_ERR_ERRHANDLER", "MPI_ERR_FILE", "MPI_ERR_FILE_EXISTS",
    "MPI_ERR_FILE_IN_USE", "MPI_ERR_GROUP", "MPI_ERR_INFO", "MPI_ERR_INFO_KEY", "MPI_ERR_INFO_NOKEY", "MPI_ERR_INFO_VALUE", "MPI_ERR_IN_STATUS", "MPI_ERR_INTERN",
    "MPI_ERR_IO", "MPI_ERR_KEYVAL", "MPI_ERR_LOCKTYPE", "MPI_ERR_NAME", "MPI_ERR_NO_MEM", "MPI_ERR_NO_SPACE", "MPI_ERR_NO_SUCH_FILE", "MPI_ERR_NOT_SAME",
    "MPI_ERR_OP", "MPI_ERR_OTHER", "MPI_ERR_PENDING", "MPI_ERR_PORT", "MPI_ERR_PROC_ABORTED", "MPI_ERR_QUOTA", "MPI_ERR_RANK", "MPI_ERR_READ_ONLY",
    "MPI_ERR_REQUEST", "MPI_ERR_RMA_ATTACH", "MPI_ERR_RMA_CONFLICT", "MPI_ERR_RMA_FLAVOR", "MPI_ERR_RMA_RANGE", "MPI_ERR_RMA_SHARED", "MPI_ERR_RMA_SYNC",
    "MPI_ERR_ROOT", "MPI_ERR_SERVICE", "MPI_ERR_SESSION", "MPI_ERR_SIZE", "MPI_ERR_SPAWN", "MPI_ERR_TAG", "MPI_ERR_TOPOLOGY", "MPI_ERR_TRUNCATE", "MPI_ERR_TYPE",
    "MPI_ERR_UNKNOWN", "MPI_ERR_UNSUPPORTED_DATAREP", "MPI_ERR_UNSUPPORTED_OPERATION", "MPI_ERR_VALUE_TOO_LARGE", "MPI_ERR_WIN", "MPI_ERR_LASTCODE",
];

fn is_message(name: &str) -> bool {
    matches!(name, "mpi.send" | "mpi.recv" | "mpi.isend" | "mpi.irecv")
}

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
    if matches!(name, "mpi.error_class" | "mpi.retval_check") {
        // `mpi.error_class %rc : !mpi.retval`, `mpi.retval_check %rc = MPI_SUCCESS : i1`
        p.value_use();
        if p.eat(Eq) {
            p.bump_any();
        }
        p.opt_attr_dict();
        if p.at(Colon) {
            p.colon_types();
        }
        return CstParserResult::Success;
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
        let message = is_message(name);
        for (i, u) in uses.into_iter().enumerate() {
            let want = if (buffers && i < 2) || (message && i == 0) { inputs.get(i).copied() } else { Some(i32t) };
            cx.operand(u, want);
        }
    }
    if matches!(name, "mpi.error_class" | "mpi.retval_check") {
        // the operand is the code, the word after `=` is the class
        if let Some(u) = cx.find(NodeKind::ValueUse) {
            cx.operand(u, Some(i32t));
        }
        let words: Vec<String> = cx.tokens().into_iter().map(|t| cx.token_text(t)).collect();
        if let Some(code) = words.iter().find_map(|w| CLASSES.iter().position(|c| c == w)) {
            let id = cx.int_id(code as i128);
            let v = cx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            cx.set_attr("class", v);
        }
        let result = if name == "mpi.retval_check" { cx.intern_type(Type::Integer(1)) } else { i32t };
        cx.results(&[result]);
        cx.add_flags(OpFlags::empty());
        return ConvertResult::Success;
    }
    // results: `comm_world`, `comm_rank` and `comm_size` write theirs before the `->`; the others only when a result is named
    let results: Vec<TypeId> = match name {
        "mpi.comm_world" => vec![i32t],
        "mpi.comm_rank" | "mpi.comm_size" | "mpi.comm_split" | "mpi.isend" | "mpi.irecv" => vec![i32t, i32t],
        _ if !written.is_empty() || (matches!(name, "mpi.init" | "mpi.finalize") && !inputs.is_empty()) => vec![i32t],
        _ => Vec::new(),
    };
    cx.results(&results);
    cx.add_flags(OpFlags::empty());
    ConvertResult::Success
}

fn is_receive(rw: &crate::parser::rewrite::Rewriter<'_, '_>, op: crate::parser::ir::ids::OpId) -> bool {
    matches!(rw.m().name(op), "mpi.recv" | "mpi.irecv")
}

fn is_send(rw: &crate::parser::rewrite::Rewriter<'_, '_>, op: crate::parser::ir::ids::OpId) -> bool {
    matches!(rw.m().name(op), "mpi.send" | "mpi.isend")
}

/// Whether the `recv` would take what the `send` sends: the same tag (the same value, or equal constants) and buffers of one type.
fn pairs(rw: &crate::parser::rewrite::Rewriter<'_, '_>, send: crate::parser::ir::ids::OpId, recv: crate::parser::ir::ids::OpId) -> bool {
    let sent: Vec<ValueId> = rw.module().op(send).operands.iter().map(|u| u.value).collect();
    let got: Vec<ValueId> = rw.module().op(recv).operands.iter().map(|u| u.value).collect();
    let (Some(&data), Some(&tag), Some(&buffer), Some(&want)) = (sent.first(), sent.get(1), got.first(), got.get(1)) else { return false };
    let same = tag == want || rw.const_int(tag).is_some_and(|t| rw.const_int(want) == Some(t));
    same && rw.module().value(data).ty == rw.module().value(buffer).ty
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
    set.on("mpi.comm_split").named("mpi-one-process").run(|rw, op| zero_or_one(rw, op, &[0, 0]));
    set.on("mpi.error_class").named("mpi-one-process").run(|rw, op| {
        let [code] = rw.operands::<1>(op)?;
        rw.replace(op, &[code])
    });
    set.on("mpi.retval_check").named("mpi-one-process").run(|rw, op| {
        let [code] = rw.operands::<1>(op)?;
        let class = rw.m().int_attr(op, "class")?.to_i64()?;
        let i32t = rw.ctx().intern_type(Type::Integer(32));
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let id = rw.module().intern_int(i128::from(class));
        let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i32t, span: TokenSpanIndex::INVALID });
        let c = rw.constant(op, typed, i32t);
        let text = rw.module().intern_string("eq");
        let p = rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
        rw.replace_with(op, OpSpec::new("arith.cmpi").operands(&[code, c]).result(i1).attr("predicate", p))
    });
    // a message to oneself: `send` is a copy taken where it stands, `recv` the other end of it
    for name in ["mpi.send", "mpi.isend"] {
        set.on(name).named("mpi-one-process").run(|rw, op| {
            // kept until its `recv` has taken it (one after it, or a nonblocking one before it); one nobody receives is dropped
            let mut later = rw.module().op(op).next;
            while later.is_valid() {
                if is_receive(rw, later) && pairs(rw, op, later) {
                    return crate::parser::rewrite::no_match();
                }
                later = rw.module().op(later).next;
            }
            let mut earlier = rw.module().op(op).prev;
            while earlier.is_valid() {
                if rw.m().name(earlier) == "mpi.irecv" && pairs(rw, op, earlier) {
                    return crate::parser::rewrite::no_match();
                }
                earlier = rw.module().op(earlier).prev;
            }
            zero_or_one(rw, op, &[0, 0][..rw.results(op).len()])
        });
    }
    for name in ["mpi.recv", "mpi.irecv"] {
        set.on(name).named("mpi-one-process").run(|rw, op| {
            let values: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
            let buffer = *values.first()?;
            // the nearest send before it that nobody has received
            let mut at = rw.module().op(op).prev;
            let mut found = None;
            while at.is_valid() {
                if is_send(rw, at) && pairs(rw, at, op) {
                    found = Some(at);
                    break;
                }
                at = rw.module().op(at).prev;
            }
            if let Some(send) = found {
                let from = rw.module().op(send).operands.first()?.value;
                let ty = rw.module().value(from).ty;
                let mail = rw.create_before(send, OpSpec::new("memref.alloc").result(ty));
                let mail = rw.results(mail)[0];
                rw.create_before(send, OpSpec::new("memref.copy").operands(&[from, mail]));
                rw.create_before(op, OpSpec::new("memref.copy").operands(&[mail, buffer]));
                rw.create_before(op, OpSpec::new("memref.dealloc").operand(mail));
                let n = rw.results(send).len();
                zero_or_one(rw, send, &[0, 0][..n])?;
                return zero_or_one(rw, op, &[0, 0][..rw.results(op).len()]);
            }
            // a receive posted before its send (`irecv`, then `isend`, then `wait`) is filled when the message is sent: that is a schedule the
            // program allows, as long as the `wait` for it does not come first (it would wait for ever)
            if rw.m().name(op) != "mpi.irecv" {
                return None;
            }
            let request = rw.results(op).get(1).copied();
            let mut at = rw.module().op(op).next;
            while at.is_valid() {
                if rw.m().name(at) == "mpi.wait" && request.is_some_and(|r| rw.module().op(at).operands.iter().any(|u| u.value == r)) {
                    return None;
                }
                if is_send(rw, at) && pairs(rw, at, op) {
                    let from = rw.module().op(at).operands.first()?.value;
                    rw.create_before(at, OpSpec::new("memref.copy").operands(&[from, buffer]));
                    let n = rw.results(at).len();
                    zero_or_one(rw, at, &[0, 0][..n])?;
                    return zero_or_one(rw, op, &[0, 0][..rw.results(op).len()]);
                }
                at = rw.module().op(at).next;
            }
            None
        });
    }
    // a `wait` for a receive that is not yet lowered stays with it: whether the message was sent before the wait decides if the receive has a meaning
    set.on("mpi.wait").named("mpi-one-process").run(|rw, op| {
        let request = rw.module().op(op).operands.first()?.value;
        if rw.m().defining_op(request).is_some_and(|d| rw.m().name(d) == "mpi.irecv") {
            return crate::parser::rewrite::no_match();
        }
        zero_or_one(rw, op, &[0])
    });
    for name in ["mpi.init", "mpi.finalize", "mpi.barrier"] {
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
