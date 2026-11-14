//! `gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) { … }`: syntax, IR and printing.

use std::fmt;

use dark_lang_diagnostics::errors::diganostic_error::UnexpectedOperandCount;

use crate::{
    lexer::tokens::IrTokenKind::{Comma, LBracket, LParen, RBracket, RParen},
    parser::{
        convert::dialect::OpConv,
        cst::{node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue,
            context::Context,
            dumper::{DumpItem, Writer},
            module::Module,
            types::Type,
        },
    },
};

pub(super) fn parse(p: &mut Parser) {
    // device("nvidia"): which kind of device runs the kernel (`any`, the default, takes whatever there is, the CPU too)
    if p.opt_keyword("device") {
        let m = p.start();
        if p.expect(LParen) {
            p.attr_value();
            p.expect(RParen);
        }
        m.complete(p, NodeKind::Field);
    }
    p.expect_kw("blocks");
    p.operands_in(LParen, RParen);
    p.expect_kw("threads");
    p.operands_in(LParen, RParen);
    // buffers(%a[%bytes_a], %b[%bytes_b]): the memory the kernel reads and writes, for a device that has memory of its own
    if p.opt_keyword("buffers") && p.expect(LParen) {
        p.delimited(RParen, Some(Comma), |p| {
            let item = p.start();
            p.value_use();
            if p.expect(LBracket) {
                p.value_use();
                p.expect(RBracket);
            }
            item.complete(p, NodeKind::ParamItem);
        });
    }
    // stream(%s): the stream the launch is on (launches on one stream run in order, and so do all of them: each finishes before it returns)
    if p.opt_keyword("stream") {
        let m = p.start();
        if p.expect(LParen) {
            p.value_use();
            p.expect(RParen);
        }
        m.complete(p, NodeKind::ParamList);
    }
    // -> i64: the launch is asynchronous and gives a token for `gpu.wait`
    p.opt_result_types();
    p.region();
    p.opt_attributes();
}

pub(super) fn convert(cx: &mut OpConv) {
    let index = cx.intern_type(Type::Index);
    // the device the launch is for
    if let Some(device) = cx.find(NodeKind::Field) {
        if let Some(value) = cx.find_in(device, NodeKind::AttrValue) {
            let attr = cx.attr(value);
            cx.set_attr("device", attr);
        }
    }
    for list in cx.find_all(NodeKind::OperandList) {
        let got = cx
            .children(list)
            .into_iter()
            .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
            .count();
        cx.operands(list, Some(index));
        if got != 3 {
            let at = cx.at();
            cx.error(
                at,
                UnexpectedOperandCount::diag("gpu.launch sizes", "3 (x, y, z)", got),
            );
        }
    }
    // after the sizes: each buffer's address and its size in bytes
    for item in cx.find_all(NodeKind::ParamItem) {
        let uses: Vec<_> = cx
            .children(item)
            .into_iter()
            .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
            .collect();
        for (i, u) in uses.into_iter().enumerate() {
            cx.operand(u, if i == 1 { Some(index) } else { None });
        }
    }
    // the stream comes last
    if let Some(list) = cx.find(NodeKind::ParamList) {
        let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
        for u in uses {
            cx.operand(u, None);
        }
    }
    if let Some(region) = cx.find(NodeKind::Region) {
        let r = cx.region(region);
        cx.ensure_terminator(r, "gpu.terminator");
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    let declared = crate::parser::dialects::scf::convert::result_types(cx);
    cx.results(&declared);
}

pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    item: &DumpItem<'_>,
) -> Option<fmt::Result> {
    let DumpItem::Operation(op) = item else {
        return None;
    };
    if module.get_string(op.name) != "gpu.launch" || op.operands.len() < 6 || op.regions.len() != 1 {
        return None;
    }
    Some((|| {
        w.write_str("gpu.launch ")?;
        if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(op.attrs) {
            let key = module.attr_key("device");
            if let Some(AttrValue::Str(id, _)) = items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v)) {
                write!(w, "device({:?}) ", module.get_string(*id))?;
            }
        }
        w.write_str("blocks(")?;
        w.write_uses(module, &op.operands[..3])?;
        w.write_str(") threads(")?;
        w.write_uses(module, &op.operands[3..6])?;
        w.write_str(")")?;
        // an odd count: the last operand is the stream
        let streamed = op.operands.len() % 2 == 1;
        let buffers = &op.operands[6..op.operands.len() - usize::from(streamed)];
        if !buffers.is_empty() {
            w.write_str(" buffers(")?;
            for (i, pair) in buffers.chunks(2).enumerate() {
                if i != 0 {
                    w.write_str(", ")?;
                }
                w.write_uses(module, &pair[..1])?;
                w.write_str("[")?;
                w.write_uses(module, &pair[1..])?;
                w.write_str("]")?;
            }
            w.write_str(")")?;
        }
        if streamed {
            w.write_str(" stream(")?;
            w.write_uses(module, &op.operands[op.operands.len() - 1..])?;
            w.write_str(")")?;
        }
        if !op.results.is_empty() {
            w.write_str(" -> ")?;
            for (i, (v, _)) in op.results.iter().enumerate() {
                if i != 0 {
                    w.write_str(", ")?;
                }
                w.write_type(ctx, module, module.value(*v).ty)?;
            }
        }
        w.write_str(" ")?;
        w.write_region_body(ctx, module, op.regions[0], false, Some("gpu.terminator"))?;
        w.write_extra_attrs(ctx, module, op.attrs, &["device"], " attributes ")
    })())
}
