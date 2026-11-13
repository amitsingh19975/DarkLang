//! `gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) { … }`: syntax, IR and printing.

use std::fmt;

use dark_lang_diagnostics::errors::diganostic_error::UnexpectedOperandCount;

use crate::{
    lexer::tokens::IrTokenKind::{LParen, RParen},
    parser::{
        convert::dialect::OpConv,
        cst::{node::NodeKind, parser::Parser},
        ir::{
            context::Context,
            dumper::{DumpItem, Writer},
            module::Module,
            types::Type,
        },
    },
};

pub(super) fn parse(p: &mut Parser) {
    p.expect_kw("blocks");
    p.operands_in(LParen, RParen);
    p.expect_kw("threads");
    p.operands_in(LParen, RParen);
    p.region();
    p.opt_attributes();
}

pub(super) fn convert(cx: &mut OpConv) {
    let index = cx.intern_type(Type::Index);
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
    if let Some(region) = cx.find(NodeKind::Region) {
        let r = cx.region(region);
        cx.ensure_terminator(r, "gpu.terminator");
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.results(&[]);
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
    if module.get_string(op.name) != "gpu.launch" || op.operands.len() != 6 || op.regions.len() != 1 {
        return None;
    }
    Some((|| {
        w.write_str("gpu.launch blocks(")?;
        w.write_uses(module, &op.operands[..3])?;
        w.write_str(") threads(")?;
        w.write_uses(module, &op.operands[3..])?;
        w.write_str(") ")?;
        w.write_region_body(ctx, module, op.regions[0], false, Some("gpu.terminator"))?;
        w.write_extra_attrs(ctx, module, op.attrs, &[], " attributes ")
    })())
}
