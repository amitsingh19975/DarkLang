//! The `linalg` dialect on buffers. Every op of MLIR's `linalg` is known (the table of `tables`); the ones that work on `memref`s are written as loop nests
//! by the VM's lowering: `fill`, `copy`, `broadcast`, `transpose`, `elementwise` (all its kinds: unary, binary and `select`), the matrix products (`matmul`, `matvec`,
//! `vecmat`, `dot`, the `batch_*` ones, `batch_reduce_matmul`, `mmt4d`, `batch_mmt4d`, `quantized_matmul`, `quantized_batch_matmul`), `contract` and `scaled_contract`
//! (by their `indexing_maps`), every convolution (`conv_1d`..`conv_3d` in all the layouts, grouped, `depthwise_*`, and the `_q` ones with zero points), every pooling,
//! `softmax`, `fill_rng_2d` (MLIR's linear congruential generator, one per element: see `lower::random_winograd`), the three `winograd_*` transforms (F(2,3), F(4,3)
//! and F(2,5), with MLIR's matrices), and the region ops `generic`, `map` and `reduce`. `linalg.pack` and `linalg.unpack` on tensors are `tensor.pack` and `tensor.unpack`
//! (renamed before `bufferize`); on buffers they are loops that write the destination. Any other op on tensors (it has results, one for each output) is made an
//! op on buffers by `bufferize`: it writes into a copy of each output, and the results are the copies.
//!
//! ```text
//! linalg.fill ins(%v : f32) outs(%m : memref<4x4xf32>)
//! linalg.matmul ins(%a, %b : memref<4x8xf32>, memref<8x4xf32>) outs(%c : memref<4x4xf32>)
//! linalg.elementwise kind=#linalg.elementwise_kind<add> ins(%a, %b : memref<4xf32>, memref<4xf32>) outs(%c : memref<4xf32>)
//! linalg.transpose ins(%a : memref<2x3xf32>) outs(%b : memref<3x2xf32>) permutation = [1, 0]
//! ```
//!
//! The operands are `ins` then `outs`; the op keeps them in that order with `operandSegmentSizes`. 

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
            // the same text as `tensor.pack` and `tensor.unpack`
            "linalg.pack" | "linalg.unpack" => {
                let tensor_name = if name == "linalg.pack" { "tensor.pack" } else { "tensor.unpack" };
                return crate::parser::dialects::tensor::more::parse(p, tensor_name).unwrap_or(CstParserResult::Skip);
            }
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
    // `dimension(1)`
    while p.at(Identifier) && p.nth_at(1, LParen) && matches!(&*p.cur_text(), "dimension" | "fmr") {
        let entry = p.start();
        let key = p.start();
        p.bump_any();
        key.complete(p, NodeKind::AttrKey);
        p.bump_any();
        p.attr_value();
        p.expect(RParen);
        entry.complete(p, NodeKind::AttrEntry);
    }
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
            "linalg.pack" | "linalg.unpack" => {
                let tensor_name = if name == "linalg.pack" { "tensor.pack" } else { "tensor.unpack" };
                return crate::parser::dialects::tensor::more::convert(cx, tensor_name).unwrap_or(ConvertResult::Skip);
            }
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
                let mut out_types: Vec<TypeId> = Vec::new();
                for (i, group) in [ins, outs].into_iter().enumerate() {
                    let Some(group) = group else { continue };
                    let mut types = Vec::new();
                    let mut list = None;
                    let mut written = Vec::new();
                    for n in cx.children(group) {
                        match cx.kind(n) {
                            NodeKind::OperandList => list = Some(n),
                            NodeKind::ExprList => types = cx.types(n),
                            NodeKind::TypeSign => {
                                for t in cx.children(n) {
                                    match cx.kind(t) {
                                        NodeKind::ExprList => written.extend(cx.types(t)),
                                        k if is_type_node(k) => written.push(cx.ty(t)),
                                        _ => {}
                                    }
                                }
                            }
                            k if is_type_node(k) => types.push(cx.ty(n)),
                            _ => {}
                        }
                    }
                    if types.is_empty() {
                        types = written;
                    }
                    counts[i] = values(cx, list, &types).len() as i64;
                    if i == 1 {
                        out_types = types;
                    }
                }
                // `map`, `reduce`, `transpose` and `broadcast` on tensors do not write their result type: it is the type of each output
                if results.is_empty() && matches!(name, "linalg.map" | "linalg.reduce" | "linalg.transpose" | "linalg.broadcast") {
                    results = out_types.into_iter().filter(|&t| matches!(cx.ctx().get_type(t.base()), Some(Type::Tensor { .. }))).collect();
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

/// `linalg.pack` and `linalg.unpack` on tensors are the ops `tensor.pack` and `tensor.unpack`; this renames them for `bufferize`, which runs it first.
pub fn tensor_lowering() -> PatternSet {
    let mut set = PatternSet::new();
    // (one with no result is on buffers: `bufferize` writes its loops)
    set.on("linalg.pack").named("linalg-pack-to-tensor").run(|rw, op| {
        if rw.results(op).is_empty() {
            return None;
        }
        rw.modify(op, |m| m.rename("tensor.pack"))
    });
    set.on("linalg.unpack").named("linalg-pack-to-tensor").run(|rw, op| {
        if rw.results(op).is_empty() {
            return None;
        }
        rw.modify(op, |m| m.rename("tensor.unpack"))
    });
    set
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
            let rest: Vec<&'static str> = self.table.mlir_ops().iter().copied().filter(|n| !LOWERED.contains(n) && !lower::extra_names().contains(n) && !matches!(*n, "linalg.contract" | "linalg.scaled_contract" | "linalg.softmax" | "linalg.pack" | "linalg.unpack")).collect();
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

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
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

impl crate::parser::ir::dialect::lsp::DialectLsp for LinalgDialect {
    fn hover_op(
        &self,
        lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let summary = match op_name {
            "linalg.fill" => Some("Fills destination buffer/tensor `outs(...)` with scalar `ins(...)`."),
            "linalg.copy" => Some("Elementwise copies `ins(...)` into `outs(...)`."),
            "linalg.matmul" => Some("2D matrix multiplication `C += A * B` (`ins(%a, %b) outs(%c)`)."),
            "linalg.matvec" => Some("Matrix-vector product `y += A * x`."),
            "linalg.vecmat" => Some("Vector-matrix product `y += x * A`."),
            "linalg.dot" => Some("Inner product of two 1D buffers/tensors into a rank-0 accumulator."),
            "linalg.batch_matmul" => Some("Batched 3D matrix multiplication `C[b] += A[b] * B[b]`."),
            "linalg.transpose" => Some("Transposes `ins(...)` into `outs(...)` using `permutation = [...]`."),
            "linalg.broadcast" => Some("Broadcasts `ins(...)` into `outs(...)` along `dimensions = [...]`."),
            "linalg.elementwise" => Some("Elementwise operation specified by `kind = #linalg.elementwise_kind<...>`."),
            "linalg.generic" => Some("Generic structured op defined by `indexing_maps`, `iterator_types`, and a body region."),
            "linalg.map" => Some("Applies a body region elementwise to `ins(...)`, writing `outs(...)`."),
            "linalg.reduce" => Some("Reduces `ins(...)` along `dimensions = [...]` using a body region."),
            "linalg.yield" => Some("Yields scalar element results from a `linalg` body region."),
            "linalg.index" => Some("Returns the current iteration index along dimension `dim` inside a `linalg` body."),
            _ => None,
        };
        let table_doc = self.table.hover_op(lsp, op, op_name);
        match (summary, table_doc) {
            (Some(s), Some(t)) => Some(format!("{s}\n\n{t}")),
            (Some(s), None) => Some(s.to_owned()),
            (None, Some(t)) => Some(t),
            (None, None) => None,
        }
    }

    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{LspCompletionKind, push_matching_snippets};
        if !line_prefix.contains("linalg.") || line_prefix.contains('{') {
            return;
        }
        push_matching_snippets(
            &[
                ("ins", "ins(%${1:a} : ${2:memref<4xf32>})", "input operands"),
                ("outs", "outs(%${1:out} : ${2:memref<4xf32>})", "output/accumulator operands"),
                ("permutation", "permutation = [${1:1, 0}]", "dimension permutation"),
                ("dimensions", "dimensions = [${1:0}]", "broadcast/reduction dimensions"),
                ("kind", "kind=#linalg.elementwise_kind<${1|add,sub,mul,div,exp,log,abs,negf,maximumf,minimumf|}>", "elementwise op kind"),
            ],
            LspCompletionKind::Keyword,
            token,
            out,
        );
    }

    fn signature_help(
        &self,
        lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        offset: usize,
        line_prefix: &str,
    ) -> Option<crate::parser::ir::dialect::lsp::LspSignature> {
        use crate::parser::ir::dialect::lsp::{LspSignature, line_op_and_rest};
        if let Some((op, rest)) = line_op_and_rest(line_prefix) {
            if !rest.is_empty() {
                let custom: Option<(&str, &[&str])> = match op {
                    "linalg.fill" => Some(("linalg.fill ins(%val : T) outs(%dst : memref/tensor)", &["ins(%val : T)", "outs(%dst : ...)"])),
                    "linalg.matmul" => Some(("linalg.matmul ins(%a, %b : ...) outs(%c : ...)", &["ins(%a, %b : ...)", "outs(%c : ...)"])),
                    "linalg.transpose" => Some(("linalg.transpose ins(%a : ...) outs(%b : ...) permutation = [...]", &["ins(...)", "outs(...)", "permutation = [...]"])),
                    _ => None,
                };
                if let Some((label, params)) = custom {
                    return Some(LspSignature {
                        label: label.to_owned(),
                        documentation: None,
                        parameters: params.iter().map(|s| (*s).to_owned()).collect(),
                        active_parameter: Some(if rest.contains("outs(") { 1 } else { 0 }),
                    });
                }
            }
        }
        self.table.signature_help(lsp, offset, line_prefix)
    }
}
