//! The `linalg` dialect on buffers. Every op of MLIR's `linalg` is known (the table of `tables`); the ones that work on `memref`s and are easy to say as a
//! loop nest are written as loops by the VM's lowering: `fill`, `copy`, `elementwise` (the kinds `add sub mul div max min exp log abs negf sqrt ceil floor`),
//! `matmul`, `matvec`, `vecmat`, `dot`, `batch_matmul` and `transpose`.
//!
//! ```text
//! linalg.fill ins(%v : f32) outs(%m : memref<4x4xf32>)
//! linalg.matmul ins(%a, %b : memref<4x8xf32>, memref<8x4xf32>) outs(%c : memref<4x4xf32>)
//! linalg.elementwise kind=#linalg.elementwise_kind<add> ins(%a, %b : memref<4xf32>, memref<4xf32>) outs(%c : memref<4xf32>)
//! linalg.transpose ins(%a : memref<2x3xf32>) outs(%b : memref<3x2xf32>) permutation = [1, 0]
//! ```
//!
//! The operands are `ins` then `outs`; the op keeps them in that order with `operandSegmentSizes`. The other ops, generic ones (`linalg.generic`, `map`,
//! `reduce`, convolutions, pooling, …) parse and print but are not lowered, and an op on tensors is not either: it stays (`E161` in the VM).

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, IrConverter, OpConv},
        cst::{
            dialect::{CstParserResult, IrCstParser},
            node::NodeKind,
            parser::Parser,
        },
        ir::{
            attr::AttrValue,
            dialect::{dialect::IrDialect, match_rule::MatchRule},
            flags::OpFlags,
            ids::{TypeId, ValueId},
            loc::TokenSpanIndex,
            types::Type,
        },
        rewrite::PatternSet,
        verify::DialectVerify,
    },
};

use super::tables::{TableDialect, data};

mod lower;

/// The ops [`lower`] removes.
const LOWERED: &[&str] = &[
    "linalg.fill",
    "linalg.copy",
    "linalg.elementwise",
    "linalg.matmul",
    "linalg.matvec",
    "linalg.vecmat",
    "linalg.dot",
    "linalg.batch_matmul",
    "linalg.transpose",
    "linalg.conv_1d",
    "linalg.conv_2d",
    "linalg.conv_2d_nhwc_hwcf",
    "linalg.pooling_nhwc_sum",
    "linalg.pooling_nhwc_max",
    "linalg.pooling_nhwc_min",
    "linalg.broadcast",
    "linalg.generic",
    "linalg.map",
    "linalg.reduce",
];

#[derive(Debug)]
pub struct LinalgDialect {
    table: TableDialect,
}

impl Default for LinalgDialect {
    fn default() -> Self {
        Self { table: TableDialect::new("linalg", data::LINALG) }
    }
}

impl IrCstParser for LinalgDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        if !self.table.valid_ops().contains(&name) {
            return CstParserResult::Skip;
        }
        match name {
            "linalg.yield" => {
                p.operands();
                p.opt_attr_dict();
                if p.at(Colon) {
                    p.colon_types();
                }
            }
            "linalg.index" => {
                p.attr_value();
                p.opt_attr_dict();
                if p.at(Colon) {
                    p.colon_type();
                }
            }
            _ => {
                // `{attrs}` and `kind=…` before the operands
                p.opt_attr_dict();
                keyword_attrs(p);
                group(p, "ins", NodeKind::ParamItem);
                group(p, "outs", NodeKind::Field);
                p.opt_result_types();
                // `permutation = [1, 0]`, `dimensions = [0]`
                keyword_attrs(p);
                // `(%in: f32, %init: f32) { … }`: the names of the body's arguments, then the body
                if p.at(LParen) {
                    let args = p.start();
                    p.bump_any();
                    p.delimited(RParen, Some(Comma), |p| {
                        let a = p.start();
                        p.value_def();
                        if p.expect(Colon) {
                            p.ty();
                        }
                        a.complete(p, NodeKind::BlockArg);
                    });
                    args.complete(p, NodeKind::BlockArgList);
                }
                if p.at(LBrace) {
                    p.region();
                }
                p.opt_attr_dict();
            }
        }
        CstParserResult::Success
    }
}

/// `kind=…`, `permutation = [1, 0]`: `name = value` entries of the op, as `AttrEntry` nodes.
fn keyword_attrs(p: &mut Parser) {
    while p.at(Identifier) && p.nth_at(1, Eq) {
        let entry = p.start();
        let key = p.start();
        p.bump_any();
        key.complete(p, NodeKind::AttrKey);
        p.bump_any();
        p.attr_value();
        entry.complete(p, NodeKind::AttrEntry);
    }
}

/// `ins(%a, %b : T, T)`: the operands and their types, in a node of `kind` (the first group is the inputs, the second the outputs).
fn group(p: &mut Parser, keyword: &str, kind: NodeKind) {
    if !p.opt_keyword(keyword) {
        return;
    }
    let m = p.start();
    if p.expect(LParen) {
        p.operands();
        if p.at(Colon) {
            p.colon_types();
        }
        p.expect(RParen);
    }
    m.complete(p, kind);
}

fn is_type_node(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType)
}

impl IrConverter for LinalgDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        if !self.table.valid_ops().contains(&name) {
            return ConvertResult::Skip;
        }
        if let Some(dict) = cx.find(NodeKind::AttrDict) {
            cx.attrs_from(dict);
        }
        match name {
            "linalg.yield" => {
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
                values(cx, list, &types);
                cx.results(&[]);
                cx.add_flags(OpFlags::TERMINATOR);
            }
            "linalg.index" => {
                if let Some(node) = cx.find(NodeKind::AttrValue) {
                    let value = cx.attr(node);
                    cx.set_attr("dim", value);
                }
                let index = cx.intern_type(Type::Index);
                cx.results(&[index]);
                cx.add_flags(OpFlags::PURE);
            }
            _ => {
                let (mut ins, mut outs, mut region, mut results) = (None, None, None, Vec::new());
                for n in cx.nodes() {
                    match cx.kind(n) {
                        NodeKind::ParamItem => ins = Some(n),
                        NodeKind::Field => outs = Some(n),
                        NodeKind::Region => region = Some(n),
                        NodeKind::AttrEntry => {
                            let key = cx.find_in(n, NodeKind::AttrKey).map(|k| cx.text_of(k));
                            let value = cx.find_in(n, NodeKind::AttrValue).map(|v| cx.attr(v));
                            if let (Some(key), Some(value)) = (key, value) {
                                cx.set_attr(&key, value);
                            }
                        }
                        NodeKind::ExprList => results = cx.types(n),
                        k if is_type_node(k) => results.push(cx.ty(n)),
                        _ => {}
                    }
                }
                let mut counts = [0i64; 2];
                for (i, group) in [ins, outs].into_iter().enumerate() {
                    let Some(group) = group else { continue };
                    let mut types = Vec::new();
                    let mut list = None;
                    for n in cx.children(group) {
                        match cx.kind(n) {
                            NodeKind::OperandList => list = Some(n),
                            NodeKind::ExprList => types = cx.types(n),
                            k if is_type_node(k) => types.push(cx.ty(n)),
                            _ => {}
                        }
                    }
                    counts[i] = values(cx, list, &types).len() as i64;
                }
                // the keyword attributes (`kind=…`, `permutation = …`) are the op's, in the order written
                let i32t = cx.intern_type(Type::Integer(32));
                let sizes = counts
                    .iter()
                    .map(|&n| {
                        let id = cx.int_id(i128::from(n));
                        AttrValue::Int(id, TokenSpanIndex::INVALID)
                    })
                    .collect();
                let segments = cx.intern_attr(AttrValue::DenseArray { elem: i32t, values: sizes, span: TokenSpanIndex::INVALID });
                cx.set_attr("operandSegmentSizes", segments);
                if let Some(region) = region {
                    // the arguments may be named in front of the body
                    let mut entry: Vec<(String, TypeId)> = Vec::new();
                    if let Some(list) = cx.find(NodeKind::BlockArgList) {
                        for a in cx.children(list) {
                            if cx.kind(a) != NodeKind::BlockArg {
                                continue;
                            }
                            let def = cx.find_in(a, NodeKind::ValueDef);
                            let ty = cx.children(a).into_iter().find(|&n| is_type_node(cx.kind(n)));
                            if let (Some(def), Some(ty)) = (def, ty) {
                                let name: String = cx.tokens_of(def).iter().skip(1).map(|&t| cx.token_text(t)).collect();
                                entry.push((name, cx.ty(ty)));
                            }
                        }
                    }
                    cx.region_with(region, crate::parser::ir::op::RegionKind::SsaCfg, &entry);
                }
                cx.results(&results);
            }
        }
        ConvertResult::Success
    }
}

/// The operands of an `OperandList`, each of the type written for it.
fn values(cx: &mut OpConv, list: Option<crate::parser::cst::NodeId>, types: &[TypeId]) -> Vec<ValueId> {
    let Some(list) = list else { return Vec::new() };
    let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
    uses.into_iter().enumerate().map(|(i, u)| cx.operand(u, types.get(i).copied())).collect()
}

impl IrDialect for LinalgDialect {
    fn name(&self) -> &'static str {
        "linalg"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        self.table.match_rules()
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        self.table.valid_ops()
    }

    /// What crosses to MLIR as it is: the ops that are not lowered to loops.
    fn mlir_ops(&self) -> &'static [&'static str] {
        static OPS: std::sync::OnceLock<&'static [&'static str]> = std::sync::OnceLock::new();
        OPS.get_or_init(|| {
            let rest: Vec<&'static str> = self.table.mlir_ops().iter().copied().filter(|n| !LOWERED.contains(n)).collect();
            Box::leak(rest.into_boxed_slice())
        })
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        self.table.op_flags(name)
    }

    fn as_verifier(&self) -> Option<&dyn DialectVerify> {
        self.table.as_verifier()
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn IrConverter> {
        Some(self)
    }

    fn lowers_to(&self) -> &'static [&'static str] {
        &["scf"]
    }

    fn lowering_patterns(&self, to: &str, patterns: &mut PatternSet) -> bool {
        if to != "scf" {
            return false;
        }
        lower::patterns(patterns);
        true
    }
}

#[cfg(test)]
mod tests;
