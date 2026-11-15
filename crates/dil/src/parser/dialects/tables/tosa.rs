//! `tosa` on tensors of numbers, lowered to `tensor.generate`: every output element is computed by a body that reads the elements of the inputs
//! it comes from (an input dimension of size 1 is broadcast). The ops are written as MLIR writes them, `tosa.add %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>`.
//!
//! What is lowered: the elementwise ops (`add sub mul maximum minimum pow intdiv`, the logical, bitwise and shift ones, `abs negate exp log ceil floor
//! sin cos tanh erf reciprocal rsqrt sigmoid logical_not bitwise_not identity clamp cast select`, and the comparisons `equal greater greater_equal`),
//! `matmul`, `reduce_sum`, `reduce_max`, `reduce_min`, `reduce_product`, `transpose` and `const`. The zero points and the shift of the quantized forms are
//! taken to be zero (`mul`, `negate`, `matmul` on integers compute in the integer type). `conv2d` and the pools take `pad` (a position outside the input adds nothing to a
//! sum). The rest is in `tosa_more`: `conv3d`, `depthwise_conv2d`, `transpose_conv2d`, `resize`, `rescale`, `apply_scale`, `table`, `scatter`, `fft2d`, `rfft2d`, `clz`, the
//! shape ops (shapes are `tensor<Nxindex>` here), the variables (a `memref.global`) and `cond_if`/`while_loop` (`scf.index_switch`, `scf.while`). Known, not lowered: the
//! block-scaled ops (`*_block_scaled`), `matmul_t`, `row_gather`, the `*_adaptive` pools and `custom` (they name hardware). Written as MLIR writes them: `pad(…) stride(…)`
//! keyword groups are read as the attributes of that name, and the generic form works too; an enum attribute is written as a string (`mode = "BILINEAR"`).
//!
//! It runs before `bufferize`, which makes the tensors buffers.

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue,
            ids::{BlockId, OpId, TypeId, ValueId},
            loc::TokenSpanIndex,
            types::{Dim, Type},
        },
        rewrite::{OpSpec, PatternSet, Rewriter},
    },
};

/// The ops [`patterns`] remove: they do not cross to MLIR as they are.
pub(super) const LOWERED: &[&str] = &[
    "tosa.add",
    "tosa.sub",
    "tosa.mul",
    "tosa.maximum",
    "tosa.minimum",
    "tosa.pow",
    "tosa.intdiv",
    "tosa.logical_and",
    "tosa.logical_or",
    "tosa.logical_xor",
    "tosa.bitwise_and",
    "tosa.bitwise_or",
    "tosa.bitwise_xor",
    "tosa.arithmetic_right_shift",
    "tosa.logical_left_shift",
    "tosa.logical_right_shift",
    "tosa.abs",
    "tosa.exp",
    "tosa.log",
    "tosa.ceil",
    "tosa.floor",
    "tosa.sin",
    "tosa.cos",
    "tosa.tanh",
    "tosa.erf",
    "tosa.negate",
    "tosa.reciprocal",
    "tosa.rsqrt",
    "tosa.sigmoid",
    "tosa.logical_not",
    "tosa.bitwise_not",
    "tosa.identity",
    "tosa.clamp",
    "tosa.cast",
    "tosa.select",
    "tosa.equal",
    "tosa.greater",
    "tosa.greater_equal",
    "tosa.reduce_sum",
    "tosa.reduce_max",
    "tosa.reduce_min",
    "tosa.reduce_product",
    "tosa.reduce_all",
    "tosa.reduce_any",
    "tosa.matmul",
    "tosa.transpose",
    "tosa.const",
    "tosa.const_shape",
    "tosa.reshape",
    "tosa.slice",
    "tosa.pad",
    "tosa.tile",
    "tosa.reverse",
    "tosa.gather",
    "tosa.argmax",
    "tosa.argmin",
    "tosa.concat",
    "tosa.conv2d",
    "tosa.max_pool2d",
    "tosa.avg_pool2d",
    "tosa.conv3d",
    "tosa.depthwise_conv2d",
    "tosa.transpose_conv2d",
    "tosa.resize",
    "tosa.rescale",
    "tosa.apply_scale",
    "tosa.table",
    "tosa.scatter",
    "tosa.fft2d",
    "tosa.rfft2d",
    "tosa.clz",
    "tosa.dim",
    "tosa.add_shape",
    "tosa.sub_shape",
    "tosa.mul_shape",
    "tosa.div_ceil_shape",
    "tosa.div_floor_shape",
    "tosa.mod_shape",
    "tosa.max_shape",
    "tosa.min_shape",
    "tosa.exp2_shape",
    "tosa.log2_ceil_shape",
    "tosa.log2_floor_shape",
    "tosa.concat_shape",
    "tosa.slice_shape",
    "tosa.assert_equal_shape",
    "tosa.variable",
    "tosa.variable_read",
    "tosa.variable_write",
    "tosa.cond_if",
    "tosa.while_loop",
    "tosa.yield",
];

pub(super) fn syntax() -> (fn(&mut Parser, &str) -> CstParserResult, fn(&mut OpConv<'_, '_>, &str) -> ConvertResult) {
    (parse, convert)
}

/// `name(value)` groups between the operands and the attributes (`pad(array<i64: 0, 0, 0, 0>) stride(…)`): `AttrEntry` nodes.
fn keyword_groups(p: &mut Parser) {
    while p.at(Identifier) && p.nth_at(1, LParen) {
        let entry = p.start();
        let key = p.start();
        p.bump_any();
        key.complete(p, NodeKind::AttrKey);
        p.bump_any();
        p.attr_value();
        p.expect(RParen);
        entry.complete(p, NodeKind::AttrEntry);
    }
}

/// `tosa.op %a, %b {attrs} : (types) -> types`
fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        "tosa.yield" => {
            p.operands();
            p.opt_attr_dict();
            if p.at(Colon) {
                p.colon_types();
            }
            return CstParserResult::Success;
        }
        // tosa.variable @name = dense<0.0> : tensor<2xf32>   or   tosa.variable @name : tensor<2xf32>
        "tosa.variable" => {
            p.symbol_ref();
            p.opt_attr_dict();
            if p.eat(Eq) {
                let init = p.start();
                p.attr_value();
                init.complete(p, NodeKind::ExprList);
            } else if p.at(Colon) {
                p.colon_type();
            }
            return CstParserResult::Success;
        }
        "tosa.variable_read" => {
            p.symbol_ref();
            p.opt_attr_dict();
            p.colon_type();
            return CstParserResult::Success;
        }
        "tosa.variable_write" => {
            p.symbol_ref();
            p.opt_attr_dict();
            if p.expect(Comma) {
                p.value_use();
            }
            p.colon_type();
            return CstParserResult::Success;
        }
        // tosa.cond_if %c (%a = %x, …) : tensor<i1> (T, …) -> U { … } else { … }
        "tosa.cond_if" => {
            p.value_use();
            if p.at(LParen) {
                crate::parser::dialects::scf::cst_parser::bindings(p);
            }
            p.colon_type();
            if p.at(LParen) {
                let list = p.start();
                p.bump_any();
                p.delimited(RParen, Some(Comma), |p| {
                    p.ty();
                });
                list.complete(p, NodeKind::Field);
            }
            p.opt_result_types();
            p.region();
            p.expect_kw("else");
            p.region();
            p.opt_attr_dict();
            return CstParserResult::Success;
        }
        // tosa.while_loop (%a = %x, …) : (T, …) -> U { cond } do { body }
        "tosa.while_loop" => {
            crate::parser::dialects::scf::cst_parser::bindings(p);
            p.colon_type();
            p.region();
            p.expect_kw("do");
            p.region();
            p.opt_attr_dict();
            return CstParserResult::Success;
        }
        _ => {}
    }
    p.operands();
    keyword_groups(p);
    p.opt_attr_dict();
    p.colon_type();
    CstParserResult::Success
}

fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    match name {
        "tosa.yield" => {
            let tys = cx.colon_types();
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (i, u) in uses.into_iter().enumerate() {
                    cx.operand(u, tys.get(i).copied());
                }
            }
            cx.results(&[]);
            cx.add_flags(crate::parser::ir::flags::OpFlags::TERMINATOR);
            return ConvertResult::Success;
        }
        "tosa.variable" | "tosa.variable_read" | "tosa.variable_write" => {
            let Some(sym) = cx.find(NodeKind::SymboldRef) else { return ConvertResult::Success };
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            let value = cx.attr(sym);
            if name == "tosa.variable" {
                if let Some(n) = cx.find_in(sym, NodeKind::Name) {
                    let text = cx.name_text(n);
                    let at = cx.at_node(n);
                    cx.set_sym_name_at(&text, at);
                    let s = cx.str_attr(&text);
                    cx.set_attr("sym_name", s);
                }
                let init = cx.children(cx.node()).into_iter().find(|&n| cx.kind(n) == NodeKind::ExprList).and_then(|l| cx.children(l).into_iter().next());
                let ty = if let Some(init) = init {
                    let v = cx.attr(init);
                    cx.set_attr("initial_value", v);
                    match cx.ctx().get_attr(v) {
                        Some(AttrValue::Dense { ty, .. }) => Some(*ty),
                        _ => None,
                    }
                } else {
                    cx.colon_type()
                };
                if let Some(ty) = ty {
                    let t = cx.type_attr(ty);
                    cx.set_attr("type", t);
                }
                cx.results(&[]);
                cx.add_flags(crate::parser::ir::flags::OpFlags::SYMBOL);
                return ConvertResult::Success;
            }
            cx.set_attr("name", value);
            let ty = cx.colon_type();
            if name == "tosa.variable_read" {
                cx.results(&ty.into_iter().collect::<Vec<_>>());
            } else {
                if let Some(u) = cx.children(cx.node()).into_iter().find(|&n| cx.kind(n) == NodeKind::ValueUse) {
                    cx.operand(u, ty);
                }
                cx.results(&[]);
            }
            return ConvertResult::Success;
        }
        "tosa.cond_if" => {
            use crate::parser::dialects::scf::convert::bindings;
            let cond_ty = cx.colon_type();
            let uses: Vec<_> = cx.children(cx.node()).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
            if let Some(&c) = uses.first() {
                cx.operand(c, cond_ty);
            }
            let mut in_types: Vec<TypeId> = Vec::new();
            if let Some(f) = cx.children(cx.node()).into_iter().find(|&n| cx.kind(n) == NodeKind::Field) {
                for n in cx.children(f) {
                    if matches!(cx.kind(n), NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType) {
                        in_types.push(cx.ty(n));
                    }
                }
            }
            let mut entry = Vec::new();
            for (i, (name, init)) in bindings(cx).into_iter().enumerate() {
                let want = in_types.get(i).copied();
                if let Some(init) = init {
                    cx.operand(init, want);
                }
                entry.push((name, want.unwrap_or(TypeId::POISON)));
            }
            let mut results = Vec::new();
            for n in cx.nodes() {
                match cx.kind(n) {
                    NodeKind::ExprList => results = cx.types(n),
                    NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType => results.push(cx.ty(n)),
                    _ => {}
                }
            }
            for r in cx.find_all(NodeKind::Region) {
                cx.region_with(r, crate::parser::ir::op::RegionKind::SsaCfg, &entry);
            }
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            cx.results(&results);
            return ConvertResult::Success;
        }
        "tosa.while_loop" => {
            use crate::parser::dialects::scf::convert::bindings;
            let sig = cx.find(NodeKind::TypeSign).and_then(|s| cx.children(s).first().copied()).map(|f| cx.ty(f)).and_then(|t| cx.type_of(t));
            let Some(Type::Func(sig)) = sig else {
                let at = cx.at();
                cx.unsupported(at, "tosa.while_loop without a function type");
                return ConvertResult::Success;
            };
            let mut entry = Vec::new();
            for (i, (name, init)) in bindings(cx).into_iter().enumerate() {
                let want = sig.inputs.get(i).copied();
                if let Some(init) = init {
                    cx.operand(init, want);
                }
                entry.push((name, want.unwrap_or(TypeId::POISON)));
            }
            for r in cx.find_all(NodeKind::Region) {
                cx.region_with(r, crate::parser::ir::op::RegionKind::SsaCfg, &entry);
            }
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            cx.results(&sig.outputs);
            return ConvertResult::Success;
        }
        _ => {}
    }
    for n in cx.nodes() {
        if cx.kind(n) == NodeKind::AttrEntry {
            let key = cx.find_in(n, NodeKind::AttrKey).map(|k| cx.text_of(k));
            let value = cx.find_in(n, NodeKind::AttrValue).map(|v| cx.attr(v));
            if let (Some(key), Some(value)) = (key, value) {
                cx.set_attr(&key, value);
            }
        }
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    let sig = cx.colon_type().and_then(|t| cx.type_of(t));
    let Some(Type::Func(sig)) = sig else {
        let at = cx.at();
        cx.unsupported(at, "a `tosa` op without `: (inputs) -> outputs`");
        return ConvertResult::Success;
    };
    if let Some(list) = cx.find(NodeKind::OperandList) {
        let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
        for (i, u) in uses.into_iter().enumerate() {
            cx.operand(u, sig.inputs.get(i).copied());
        }
    }
    cx.results(&sig.outputs);
    cx.add_flags(crate::parser::ir::flags::OpFlags::PURE);
    ConvertResult::Success
}

const BINARY: &[(&str, &str, &str)] = &[
    // (tosa op, float op, integer op)
    ("tosa.add", "arith.addf", "arith.addi"),
    ("tosa.sub", "arith.subf", "arith.subi"),
    ("tosa.mul", "arith.mulf", "arith.muli"),
    ("tosa.maximum", "arith.maximumf", "arith.maxsi"),
    ("tosa.minimum", "arith.minimumf", "arith.minsi"),
    ("tosa.pow", "math.powf", ""),
    ("tosa.intdiv", "", "arith.divsi"),
    ("tosa.logical_and", "", "arith.andi"),
    ("tosa.logical_or", "", "arith.ori"),
    ("tosa.logical_xor", "", "arith.xori"),
    ("tosa.bitwise_and", "", "arith.andi"),
    ("tosa.bitwise_or", "", "arith.ori"),
    ("tosa.bitwise_xor", "", "arith.xori"),
    ("tosa.arithmetic_right_shift", "", "arith.shrsi"),
    ("tosa.logical_left_shift", "", "arith.shli"),
    ("tosa.logical_right_shift", "", "arith.shrui"),
    ("tosa.add_shape", "", "arith.addi"),
    ("tosa.sub_shape", "", "arith.subi"),
    ("tosa.mul_shape", "", "arith.muli"),
    ("tosa.div_ceil_shape", "", "arith.ceildivsi"),
    ("tosa.div_floor_shape", "", "arith.floordivsi"),
    ("tosa.mod_shape", "", "arith.remsi"),
    ("tosa.max_shape", "", "arith.maxsi"),
    ("tosa.min_shape", "", "arith.minsi"),
];

const UNARY: &[(&str, &str, &str)] = &[
    ("tosa.abs", "math.absf", "math.absi"),
    ("tosa.exp", "math.exp", ""),
    ("tosa.log", "math.log", ""),
    ("tosa.ceil", "math.ceil", ""),
    ("tosa.floor", "math.floor", ""),
    ("tosa.sin", "math.sin", ""),
    ("tosa.cos", "math.cos", ""),
    ("tosa.tanh", "math.tanh", ""),
    ("tosa.clz", "", "math.ctlz"),
    ("tosa.erf", "math.erf", ""),
];

pub(super) fn patterns(set: &mut PatternSet) {
    for &(name, _, _) in BINARY.iter() {
        set.on(name).named("tosa-to-tensor").run(move |rw, op| elementwise(rw, op, name));
    }
    for &(name, _, _) in UNARY.iter() {
        set.on(name).named("tosa-to-tensor").run(move |rw, op| elementwise(rw, op, name));
    }
    for name in [
        "tosa.negate",
        "tosa.reciprocal",
        "tosa.rsqrt",
        "tosa.sigmoid",
        "tosa.logical_not",
        "tosa.bitwise_not",
        "tosa.identity",
        "tosa.clamp",
        "tosa.cast",
        "tosa.select",
        "tosa.equal",
        "tosa.greater",
        "tosa.greater_equal",
    ] {
        set.on(name).named("tosa-to-tensor").run(move |rw, op| elementwise(rw, op, name));
    }
    for name in ["tosa.reduce_sum", "tosa.reduce_max", "tosa.reduce_min", "tosa.reduce_product"] {
        set.on(name).named("tosa-to-tensor").run(move |rw, op| reduce(rw, op, name));
    }
    set.on("tosa.matmul").named("tosa-to-tensor").run(matmul);
    set.on("tosa.reshape").named("tosa-to-tensor").run(reshape);
    set.on("tosa.slice").named("tosa-to-tensor").run(slice);
    set.on("tosa.pad").named("tosa-to-tensor").run(pad);
    set.on("tosa.tile").named("tosa-to-tensor").run(tile);
    set.on("tosa.reverse").named("tosa-to-tensor").run(reverse);
    set.on("tosa.gather").named("tosa-to-tensor").run(gather);
    set.on("tosa.argmax").named("tosa-to-tensor").run(|rw, op| arg(rw, op, true));
    set.on("tosa.argmin").named("tosa-to-tensor").run(|rw, op| arg(rw, op, false));
    for name in ["tosa.reduce_all", "tosa.reduce_any"] {
        set.on(name).named("tosa-to-tensor").run(move |rw, op| reduce(rw, op, name));
    }
    set.on("tosa.concat").named("tosa-to-tensor").run(concat);
    set.on("tosa.conv2d").named("tosa-to-tensor").run(|rw, op| super::tosa_more::conv(rw, op, 2, false));
    set.on("tosa.max_pool2d").named("tosa-to-tensor").run(|rw, op| pool(rw, op, true));
    set.on("tosa.avg_pool2d").named("tosa-to-tensor").run(|rw, op| pool(rw, op, false));
    set.on("tosa.transpose").named("tosa-to-tensor").run(transpose);
    super::tosa_more::patterns(set);
    for name in ["tosa.const", "tosa.const_shape"] {
        set.on(name).named("tosa-to-tensor").run(constant);
    }
    fn constant(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
        use crate::parser::ir::{attr::DenseData, dense::{unpack_float, unpack_int}};
        let values = rw.m().attr(op, "values")?.clone();
        let result = *rw.results(op).first()?;
        let ty = rw.module().value(result).ty;
        let (dims, elem) = tensor(rw, result)?;
        let count: i64 = static_dims(&dims)?.iter().product();
        let float = is_float(rw, elem);
        let scalar = |rw: &mut Rewriter<'_, '_>, op: OpId, attr: AttrValue| {
            let inner = rw.ctx().intern_attr(attr);
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: elem, span: TokenSpanIndex::INVALID });
            rw.constant(op, typed, elem)
        };
        let int = |rw: &Rewriter<'_, '_>, n: i128| AttrValue::Int(rw.module().intern_int(n), TokenSpanIndex::INVALID);
        let real = |rw: &Rewriter<'_, '_>, f: f64| {
            // the shortest decimal that reads back as `f`: digits and a power of ten
            let text = format!("{f}");
            let (whole, frac) = text.split_once('.').unwrap_or((&text, ""));
            let digits: rug::Integer = format!("{whole}{frac}").parse().unwrap_or_else(|_| rug::Integer::from(0));
            let real = dark_lang_common::value_store::Real::new(digits, rug::Integer::from(-(frac.len() as i64)), true);
            AttrValue::Real(rw.module().buf.value_store.intern_real(real), TokenSpanIndex::INVALID)
        };
        let AttrValue::Dense { data, .. } = &values else { return None };
        // a splat is one value spread; the rest are listed
        if let DenseData::Splat(v) = data {
            let one = scalar(rw, op, (**v).clone());
            return rw.replace_with(op, OpSpec::new("tensor.splat").operand(one).result(ty));
        }
        let mut elements = Vec::new();
        for i in 0..count as u64 {
            let attr = match data {
                DenseData::Packed { kind, .. } => {
                    if float || *kind == crate::parser::ir::attr::ElemKind::Float {
                        real(rw, unpack_float(rw.ctx(), data, i)?)
                    } else {
                        int(rw, i128::from(unpack_int(rw.ctx(), data, i)?))
                    }
                }
                DenseData::Floats(bits) => real(rw, f64::from_bits(*bits.get(i as usize)?)),
                DenseData::Ints(v) => int(rw, *v.get(i as usize)?),
                _ => return None,
            };
            elements.push(scalar(rw, op, attr));
        }
        rw.replace_with(op, OpSpec::new("tensor.from_elements").operands(&elements).result(ty))
    }
}

/// The patterns, for `bufferize`, which runs them first.
pub fn lowering() -> PatternSet {
    let mut set = PatternSet::new();
    patterns(&mut set);
    set
}

pub(super) type Rw<'a, 'b> = Rewriter<'a, 'b>;

pub(super) fn operands_of(rw: &Rw, op: OpId) -> Vec<ValueId> {
    rw.module().op(op).operands.iter().map(|u| u.value).collect()
}

pub(super) fn tensor(rw: &Rw, v: ValueId) -> Option<(Vec<Dim>, TypeId)> {
    match rw.ctx().get_type(rw.module().value(v).ty.base())? {
        Type::Tensor { elem, dims, .. } => Some((dims.to_vec(), *elem)),
        _ => None,
    }
}

pub(super) fn is_float(rw: &Rw, ty: TypeId) -> bool {
    matches!(rw.ctx().get_type(ty.base()), Some(Type::Float(_)))
}

pub(super) fn int_width(rw: &Rw, ty: TypeId) -> Option<u32> {
    match rw.ctx().get_type(ty.base())? {
        Type::Integer(n) => Some(*n),
        _ => None,
    }
}

/// Builds the body of one `tensor.generate`.
pub(super) struct Body<'r, 'a, 'b> {
    pub(super) rw: &'r mut Rw<'a, 'b>,
    pub(super) block: BlockId,
    pub(super) index: TypeId,
    /// When set, ops are made before it instead of at the end of `block`.
    pub(super) anchor: Option<OpId>,
}

impl Body<'_, '_, '_> {
    pub(super) fn make(&mut self, spec: OpSpec) -> ValueId {
        let made = match self.anchor {
            Some(anchor) => self.rw.create_before(anchor, spec),
            None => self.rw.create_at_end(self.block, spec),
        };
        self.rw.results(made).first().copied().unwrap_or(ValueId::INVALID)
    }

    pub(super) fn constant(&mut self, attr: AttrValue, ty: TypeId) -> ValueId {
        let inner = self.rw.ctx().intern_attr(attr);
        let typed = self.rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
        self.make(OpSpec::new("arith.constant").result(ty).attr("value", typed))
    }

    pub(super) fn index_const(&mut self, n: i64) -> ValueId {
        let id = self.rw.module().intern_int(i128::from(n));
        let ty = self.index;
        self.constant(AttrValue::Int(id, TokenSpanIndex::INVALID), ty)
    }

    pub(super) fn int_const(&mut self, n: i128, ty: TypeId) -> ValueId {
        let id = self.rw.module().intern_int(n);
        self.constant(AttrValue::Int(id, TokenSpanIndex::INVALID), ty)
    }

    pub(super) fn float_const(&mut self, mantissa: i64, exponent: i64, ty: TypeId) -> ValueId {
        let real = dark_lang_common::value_store::Real::new(rug::Integer::from(mantissa), rug::Integer::from(exponent), true);
        let id = self.rw.module().buf.value_store.intern_real(real);
        self.constant(AttrValue::Real(id, TokenSpanIndex::INVALID), ty)
    }

    /// The element of `t` at the position `ivs` of the output (a dimension of size 1 is broadcast).
    pub(super) fn load(&mut self, t: ValueId, out: &[Dim], ivs: &[ValueId]) -> Option<ValueId> {
        let (dims, elem) = tensor(self.rw, t)?;
        if dims.len() != ivs.len() {
            return None;
        }
        let mut args = vec![t];
        for (d, dim) in dims.iter().enumerate() {
            let broadcast = matches!(dim, Dim::Fixed(1)) && !matches!(out[d], Dim::Fixed(1));
            args.push(if broadcast { self.index_const(0) } else { ivs[d] });
        }
        Some(self.make(OpSpec::new("tensor.extract").operands(&args).result(elem)))
    }
}

/// Replaces `op` by a `tensor.generate` of its result type whose element is `body(ivs, out dims)`.
pub(super) fn generate(rw: &mut Rw, op: OpId, sizes_from: ValueId, body: impl FnOnce(&mut Body, &[ValueId], &[Dim]) -> Option<ValueId>) -> Option<()> {
    let result = *rw.results(op).first()?;
    let made = generate_value(rw, op, result, sizes_from, body)?;
    rw.replace(op, &[made])
}

/// The `tensor.generate` of the type of `result` (a result of `op`), made before `op`; `op` stays.
pub(super) fn generate_value(rw: &mut Rw, op: OpId, result: ValueId, sizes_from: ValueId, body: impl FnOnce(&mut Body, &[ValueId], &[Dim]) -> Option<ValueId>) -> Option<ValueId> {
    let (out, _) = tensor(rw, result)?;
    let result_ty = rw.module().value(result).ty;
    let index = rw.ctx().intern_type(Type::Index);
    // the dynamic sizes: those of the input the shapes come from
    let mut sizes = Vec::new();
    for (d, dim) in out.iter().enumerate() {
        if !matches!(dim, Dim::Fixed(_)) {
            let id = rw.module().intern_int(d as i128);
            let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
            let at = rw.constant(op, typed, index);
            let made = rw.create_before(op, OpSpec::new("tensor.dim").operands(&[sizes_from, at]).result(index));
            sizes.push(rw.results(made)[0]);
        }
    }
    let each = rw.create_before(op, OpSpec::new("tensor.generate").operands(&sizes).result(result_ty));
    let (_, block) = rw.create_region(each, &vec![index; out.len()]);
    let ivs: Vec<ValueId> = rw.block_args(block).to_vec();
    let value = {
        let mut b = Body { rw, block, index, anchor: None };
        body(&mut b, &ivs, &out)?
    };
    rw.create_at_end(block, OpSpec::new("tensor.yield").operand(value));
    Some(rw.results(each)[0])
}

fn elementwise(rw: &mut Rw, op: OpId, name: &'static str) -> Option<()> {
    let operands = operands_of(rw, op);
    let first = *operands.first()?;
    let (_, in_elem) = tensor(rw, first)?;
    let result = *rw.results(op).first()?;
    let (_, out_elem) = tensor(rw, result)?;
    let float = is_float(rw, in_elem);
    // the attributes `clamp` and the others read
    let attr = |rw: &Rw, key: &str| rw.m().attr(op, key).cloned();
    let clamp = (attr(rw, "min_val"), attr(rw, "max_val"));
    // a tensor operand that is data (the zero points and shifts of the quantized forms are scalars: only the first operands are read)
    let data = match name {
        "tosa.negate" | "tosa.mul" => operands.len().min(2).min(if name == "tosa.negate" { 1 } else { 2 }),
        "tosa.select" => 3,
        _ => operands.len(),
    };
    generate(rw, op, first, move |b, ivs, out| {
        let mut args = Vec::new();
        for &t in operands.iter().take(data) {
            args.push(b.load(t, out, ivs)?);
        }
        let spec = |n: &'static str, a: &[ValueId]| OpSpec::new(n).operands(a).result(out_elem);
        let x = args[0];
        Some(match name {
            n if BINARY.iter().any(|(t, _, _)| *t == n) => {
                let &(_, f, i) = BINARY.iter().find(|(t, _, _)| *t == n)?;
                let chosen = if float { f } else { i };
                if chosen.is_empty() {
                    return None;
                }
                b.make(spec(chosen, &args))
            }
            n if UNARY.iter().any(|(t, _, _)| *t == n) => {
                let &(_, f, i) = UNARY.iter().find(|(t, _, _)| *t == n)?;
                let chosen = if float { f } else { i };
                if chosen.is_empty() {
                    return None;
                }
                b.make(spec(chosen, &args))
            }
            "tosa.identity" => x,
            "tosa.negate" => {
                if float {
                    b.make(spec("arith.negf", &[x]))
                } else {
                    let zero = b.int_const(0, out_elem);
                    b.make(spec("arith.subi", &[zero, x]))
                }
            }
            "tosa.reciprocal" if float => {
                let one = b.float_const(10, -1, out_elem);
                b.make(spec("arith.divf", &[one, x]))
            }
            "tosa.rsqrt" if float => {
                let root = b.make(spec("math.sqrt", &[x]));
                let one = b.float_const(10, -1, out_elem);
                b.make(spec("arith.divf", &[one, root]))
            }
            "tosa.sigmoid" if float => {
                let negated = b.make(spec("arith.negf", &[x]));
                let e = b.make(spec("math.exp", &[negated]));
                let one = b.float_const(10, -1, out_elem);
                let sum = b.make(spec("arith.addf", &[one, e]));
                b.make(spec("arith.divf", &[one, sum]))
            }
            "tosa.logical_not" | "tosa.bitwise_not" => {
                let all = b.int_const(-1, out_elem);
                b.make(spec("arith.xori", &[x, all]))
            }
            "tosa.clamp" => {
                let (Some(lo), Some(hi)) = (clamp.0.clone(), clamp.1.clone()) else { return None };
                let strip = |v: AttrValue| match v {
                    AttrValue::Typed { value, .. } => b_attr(b, value),
                    other => Some(other),
                };
                let (lo, hi) = (strip(lo)?, strip(hi)?);
                let (lo, hi) = (b.constant(lo, out_elem), b.constant(hi, out_elem));
                let (min, max) = if float { ("arith.minimumf", "arith.maximumf") } else { ("arith.minsi", "arith.maxsi") };
                let upper = b.make(spec(min, &[x, hi]));
                b.make(spec(max, &[upper, lo]))
            }
            "tosa.cast" => cast(b, x, in_elem, out_elem)?,
            "tosa.select" => b.make(OpSpec::new("arith.select").operands(&[args[0], args[1], args[2]]).result(out_elem)),
            "tosa.equal" | "tosa.greater" | "tosa.greater_equal" => {
                let i1 = b.rw.ctx().intern_type(Type::Integer(1));
                let (name, predicate) = match (name, float) {
                    ("tosa.equal", true) => ("arith.cmpf", "oeq"),
                    ("tosa.greater", true) => ("arith.cmpf", "ogt"),
                    ("tosa.greater_equal", true) => ("arith.cmpf", "oge"),
                    ("tosa.equal", false) => ("arith.cmpi", "eq"),
                    ("tosa.greater", false) => ("arith.cmpi", "sgt"),
                    _ => ("arith.cmpi", "sge"),
                };
                let text = b.rw.module().intern_string(predicate);
                let p = b.rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
                b.make(OpSpec::new(name).operands(&args).result(i1).attr("predicate", p))
            }
            _ => return None,
        })
    })
}

/// The attribute behind an `AttrId` (a typed literal keeps its literal in another attribute).
pub(super) fn b_attr(b: &Body, id: crate::parser::ir::ids::AttrId) -> Option<AttrValue> {
    b.rw.ctx().get_attr(id).cloned()
}

pub(super) fn cast(b: &mut Body, x: ValueId, from: TypeId, to: TypeId) -> Option<ValueId> {
    if from == to {
        return Some(x);
    }
    let (ff, tf) = (is_float(b.rw, from), is_float(b.rw, to));
    let spec = |n: &'static str| OpSpec::new(n).operand(x).result(to);
    Some(match (ff, tf) {
        (true, true) => {
            // wider or narrower
            let (fw, tw) = (float_bits(b.rw, from)?, float_bits(b.rw, to)?);
            b.make(spec(if tw > fw { "arith.extf" } else { "arith.truncf" }))
        }
        (false, true) => b.make(spec("arith.sitofp")),
        (true, false) => b.make(spec("arith.fptosi")),
        (false, false) => {
            let (fw, tw) = (int_width(b.rw, from)?, int_width(b.rw, to)?);
            if tw == 1 {
                let zero = b.int_const(0, from);
                let text = b.rw.module().intern_string("ne");
                let p = b.rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
                return Some(b.make(OpSpec::new("arith.cmpi").operands(&[x, zero]).result(to).attr("predicate", p)));
            }
            b.make(spec(if tw > fw { "arith.extsi" } else if tw < fw { "arith.trunci" } else { return Some(x) }))
        }
    })
}

pub(super) fn float_bits(rw: &Rw, ty: TypeId) -> Option<u32> {
    match rw.ctx().get_type(ty.base())? {
        Type::Float(k) => Some(k.width()),
        _ => None,
    }
}

pub(super) fn axis(rw: &Rw, op: OpId) -> Option<usize> {
    match rw.m().attr(op, "axis")? {
        AttrValue::Int(id, _) => rw.module().integer(*id)?.to_usize(),
        AttrValue::Typed { value, .. } => match rw.ctx().get_attr(*value)? {
            AttrValue::Int(id, _) => rw.module().integer(*id)?.to_usize(),
            _ => None,
        },
        _ => None,
    }
}

/// A `scf.for` over `0..n` carrying one value, in `b`'s block, whose body `body(b, iv, acc)` gives the next value; the loop's result.
pub(super) fn fold(b: &mut Body, n: ValueId, init: ValueId, elem: TypeId, body: impl FnOnce(&mut Body, ValueId, ValueId) -> Option<ValueId>) -> Option<ValueId> {
    let zero = b.index_const(0);
    let one = b.index_const(1);
    let made = b.rw.create_at_end(b.block, OpSpec::new("scf.for").operands(&[zero, n, one, init]).result(elem));
    let (_, inner) = b.rw.create_region(made, &[b.index, elem]);
    let params = b.rw.block_args(inner).to_vec();
    let value = {
        let mut ib = Body { rw: b.rw, block: inner, index: b.index, anchor: None };
        body(&mut ib, params[0], params[1])?
    };
    b.rw.create_at_end(inner, OpSpec::new("scf.yield").operand(value));
    Some(b.rw.results(made)[0])
}

/// The size of dimension `d` of `t`.
pub(super) fn size_of(b: &mut Body, t: ValueId, d: usize) -> Option<ValueId> {
    let (dims, _) = tensor(b.rw, t)?;
    Some(match dims.get(d)? {
        Dim::Fixed(n) => b.index_const(*n as i64),
        _ => {
            let at = b.index_const(d as i64);
            let index = b.index;
            b.make(OpSpec::new("tensor.dim").operands(&[t, at]).result(index))
        }
    })
}

fn reduce(rw: &mut Rw, op: OpId, name: &'static str) -> Option<()> {
    let [x] = rw.operands::<1>(op)?;
    let axis = axis(rw, op)?;
    let (_, elem) = tensor(rw, x)?;
    let float = is_float(rw, elem);
    generate(rw, op, x, move |b, ivs, _| {
        let n = size_of(b, x, axis)?;
        // the first element along the axis starts the fold, so no identity is needed for max and min
        let mut first = ivs.to_vec();
        first[axis] = b.index_const(0);
        let mut args = vec![x];
        args.extend(first);
        let init = b.make(OpSpec::new("tensor.extract").operands(&args).result(elem));
        let ivs = ivs.to_vec();
        let combine = match (name, float) {
            ("tosa.reduce_sum", true) => "arith.addf",
            ("tosa.reduce_sum", false) => "arith.addi",
            ("tosa.reduce_product", true) => "arith.mulf",
            ("tosa.reduce_product", false) => "arith.muli",
            ("tosa.reduce_all", _) => "arith.andi",
            ("tosa.reduce_any", _) => "arith.ori",
            ("tosa.reduce_max", true) => "arith.maximumf",
            ("tosa.reduce_max", false) => "arith.maxsi",
            ("tosa.reduce_min", true) => "arith.minimumf",
            _ => "arith.minsi",
        };
        // sums and products fold the whole axis from their identity; the first element is the identity of the others
        let identity_first = matches!(name, "tosa.reduce_max" | "tosa.reduce_min" | "tosa.reduce_all" | "tosa.reduce_any");
        let start = if identity_first {
            init
        } else if matches!(name, "tosa.reduce_sum") {
            if float { b.float_const(0, 0, elem) } else { b.int_const(0, elem) }
        } else if float {
            b.float_const(10, -1, elem)
        } else {
            b.int_const(1, elem)
        };
        fold(b, n, start, elem, move |ib, k, acc| {
            let mut at = ivs.clone();
            at[axis] = k;
            let mut args = vec![x];
            args.extend(at);
            let v = ib.make(OpSpec::new("tensor.extract").operands(&args).result(elem));
            Some(ib.make(OpSpec::new(combine).operands(&[acc, v]).result(elem)))
        })
    })
}

fn matmul(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let (a, bm) = (*operands.first()?, *operands.get(1)?);
    let (_, elem) = tensor(rw, a)?;
    let (_, out_elem) = tensor(rw, *rw.results(op).first()?)?;
    let float = is_float(rw, elem);
    generate(rw, op, a, move |b, ivs, _| {
        // out[n, h, w] = sum over c of a[n, h, c] * b[n, c, w]
        let [n, h, w] = <[ValueId; 3]>::try_from(ivs.to_vec()).ok()?;
        let count = size_of(b, a, 2)?;
        let init = if float { b.float_const(0, 0, out_elem) } else { b.int_const(0, out_elem) };
        fold(b, count, init, out_elem, move |ib, c, acc| {
            let x = ib.make(OpSpec::new("tensor.extract").operands(&[a, n, h, c]).result(elem));
            let y = ib.make(OpSpec::new("tensor.extract").operands(&[bm, n, c, w]).result(elem));
            let (mul, add) = if float { ("arith.mulf", "arith.addf") } else { ("arith.muli", "arith.addi") };
            let product = ib.make(OpSpec::new(mul).operands(&[x, y]).result(out_elem));
            Some(ib.make(OpSpec::new(add).operands(&[acc, product]).result(out_elem)))
        })
    })
}

fn transpose(rw: &mut Rw, op: OpId) -> Option<()> {
    let [x] = rw.operands::<1>(op)?;
    let perms: Vec<usize> = match rw.m().attr(op, "perms")? {
        AttrValue::DenseArray { values, .. } | AttrValue::List(values, _) => values
            .iter()
            .map(|v| match v {
                AttrValue::Int(id, _) => rw.module().integer(*id).and_then(|n| n.to_usize()),
                _ => None,
            })
            .collect::<Option<_>>()?,
        _ => return None,
    };
    let (_, elem) = tensor(rw, x)?;
    // the size a dynamic output dimension takes is the input's dimension it came from
    generate(rw, op, x, move |b, ivs, _| {
        // output dimension `j` is input dimension `perms[j]`
        let mut at = vec![ivs[0]; perms.len()];
        for (j, &p) in perms.iter().enumerate() {
            *at.get_mut(p)? = ivs[j];
        }
        let mut args = vec![x];
        args.extend(at);
        Some(b.make(OpSpec::new("tensor.extract").operands(&args).result(elem)))
    })
}

/// The ints of an array attribute (`stride = array<i64: 1, 1>`).
pub(super) fn ints(rw: &Rw, op: OpId, key: &str) -> Option<Vec<i64>> {
    match rw.m().attr(op, key)? {
        AttrValue::DenseArray { values, .. } | AttrValue::List(values, _) => values
            .iter()
            .map(|v| match v {
                AttrValue::Int(id, _) => rw.module().integer(*id).and_then(|n| n.to_i64()),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

pub(super) fn static_dims(dims: &[Dim]) -> Option<Vec<i64>> {
    dims.iter().map(|d| if let Dim::Fixed(n) = d { Some(*n as i64) } else { None }).collect()
}

pub(super) fn index_binary(b: &mut Body, name: &'static str, x: ValueId, y: ValueId) -> ValueId {
    let index = b.index;
    b.make(OpSpec::new(name).operands(&[x, y]).result(index))
}

/// The same elements in another shape (static shapes): each output position is a linear offset, read back as an input position.
fn reshape(rw: &mut Rw, op: OpId) -> Option<()> {
    let x = *operands_of(rw, op).first()?;
    let (in_dims, elem) = tensor(rw, x)?;
    let in_dims = static_dims(&in_dims)?;
    let (out_dims, _) = tensor(rw, *rw.results(op).first()?)?;
    let out_dims = static_dims(&out_dims)?;
    generate(rw, op, x, move |b, ivs, _| {
        let mut linear = b.index_const(0);
        let mut stride = 1i64;
        for (j, dim) in out_dims.iter().enumerate().rev() {
            let k = b.index_const(stride);
            let term = index_binary(b, "arith.muli", ivs[j], k);
            linear = index_binary(b, "arith.addi", linear, term);
            stride *= dim;
        }
        let mut args = vec![x];
        let mut stride = in_dims.iter().product::<i64>();
        for dim in &in_dims {
            stride /= dim;
            let (s, n) = (b.index_const(stride), b.index_const(*dim));
            let q = index_binary(b, "arith.divui", linear, s);
            args.push(index_binary(b, "arith.remui", q, n));
        }
        Some(b.make(OpSpec::new("tensor.extract").operands(&args).result(elem)))
    })
}

/// Tensors joined along `axis`: each output element comes from the input whose range holds its position.
fn concat(rw: &mut Rw, op: OpId) -> Option<()> {
    let inputs = operands_of(rw, op);
    let axis = axis(rw, op)?;
    let mut sizes = Vec::new();
    let mut elem = None;
    for &t in &inputs {
        let (dims, e) = tensor(rw, t)?;
        let Dim::Fixed(n) = *dims.get(axis)? else { return None };
        sizes.push(n as i64);
        elem = Some(e);
    }
    let elem = elem?;
    let first = *inputs.first()?;
    generate(rw, op, first, move |b, ivs, _| {
        let position = ivs[axis];
        let mut offset = 0i64;
        let mut result: Option<ValueId> = None;
        for (&t, &n) in inputs.iter().zip(&sizes) {
            // the position in this input, held inside it so the read is always valid
            let (lo, hi, off) = (b.index_const(0), b.index_const(n - 1), b.index_const(offset));
            let shifted = index_binary(b, "arith.subi", position, off);
            let above = index_binary(b, "arith.maxsi", shifted, lo);
            let at = index_binary(b, "arith.minsi", above, hi);
            let mut args = vec![t];
            for (d, &iv) in ivs.iter().enumerate() {
                args.push(if d == axis { at } else { iv });
            }
            let value = b.make(OpSpec::new("tensor.extract").operands(&args).result(elem));
            result = Some(match result {
                None => value,
                Some(previous) => {
                    let i1 = b.rw.ctx().intern_type(Type::Integer(1));
                    let text = b.rw.module().intern_string("sge");
                    let p = b.rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
                    let from = b.index_const(offset);
                    let inside = b.make(OpSpec::new("arith.cmpi").operands(&[position, from]).result(i1).attr("predicate", p));
                    b.make(OpSpec::new("arith.select").operands(&[inside, value, previous]).result(elem))
                }
            });
            offset += n;
        }
        result
    })
}

/// `tosa.conv2d` with no padding: `out[n, oh, ow, oc] = bias[oc] + sum of in[n, oh*sh + kh*dh, ow*sw + kw*dw, ic] * w[oc, kh, kw, ic]`.
/// `tosa.max_pool2d` and `tosa.avg_pool2d` with no padding.
fn pool(rw: &mut Rw, op: OpId, max: bool) -> Option<()> {
    let [input] = [*operands_of(rw, op).first()?];
    if ints(rw, op, "pad").is_some_and(|p| p.iter().any(|&v| v != 0)) {
        return None;
    }
    let kernel = ints(rw, op, "kernel")?;
    let stride = ints(rw, op, "stride").unwrap_or_else(|| vec![1, 1]);
    let (kh, kw, sh, sw) = (*kernel.first()?, *kernel.get(1)?, *stride.first()?, *stride.get(1)?);
    let (_, elem) = tensor(rw, input)?;
    let float = is_float(rw, elem);
    if !max && !float {
        return None;
    }
    generate(rw, op, input, move |b, ivs, _| {
        let [n, oh, ow, c] = <[ValueId; 4]>::try_from(ivs.to_vec()).ok()?;
        let origin = |b: &mut Body, i: ValueId, j: ValueId| {
            let (fh, fw) = (b.index_const(sh), b.index_const(sw));
            let a = index_binary(b, "arith.muli", oh, fh);
            let y = index_binary(b, "arith.addi", a, i);
            let a2 = index_binary(b, "arith.muli", ow, fw);
            let x = index_binary(b, "arith.addi", a2, j);
            (y, x)
        };
        let zero = b.index_const(0);
        let init = if max {
            let (y, x) = origin(b, zero, zero);
            b.make(OpSpec::new("tensor.extract").operands(&[input, n, y, x, c]).result(elem))
        } else {
            b.float_const(0, 0, elem)
        };
        let ch = b.index_const(kh);
        let total = fold(b, ch, init, elem, move |hb, i, acc_h| {
            let cw = hb.index_const(kw);
            fold(hb, cw, acc_h, elem, move |wb, j, acc| {
                let (fh, fw) = (wb.index_const(sh), wb.index_const(sw));
                let a = index_binary(wb, "arith.muli", oh, fh);
                let y = index_binary(wb, "arith.addi", a, i);
                let a2 = index_binary(wb, "arith.muli", ow, fw);
                let x = index_binary(wb, "arith.addi", a2, j);
                let v = wb.make(OpSpec::new("tensor.extract").operands(&[input, n, y, x, c]).result(elem));
                let name = match (max, float) {
                    (true, true) => "arith.maximumf",
                    (true, false) => "arith.maxsi",
                    _ => "arith.addf",
                };
                Some(wb.make(OpSpec::new(name).operands(&[acc, v]).result(elem)))
            })
        })?;
        if max {
            Some(total)
        } else {
            let count = b.float_const(kh * kw, 0, elem);
            Some(b.make(OpSpec::new("arith.divf").operands(&[total, count]).result(elem)))
        }
    })
}

/// The integers a shape operand holds when they are known: a `tosa.const_shape` or the elements it was made into.
pub(super) fn static_ints(rw: &Rw, v: ValueId) -> Option<Vec<i64>> {
    use crate::parser::ir::{attr::DenseData, dense::unpack_int};
    let def = rw.m().defining_op(v)?;
    match rw.m().name(def) {
        "tosa.const_shape" | "tosa.const" => match rw.m().attr(def, "values")? {
            AttrValue::Dense { data: DenseData::Packed { count, .. }, .. } => {
                let data = match rw.m().attr(def, "values")? {
                    AttrValue::Dense { data, .. } => data,
                    _ => return None,
                };
                (0..*count).map(|i| unpack_int(rw.ctx(), data, i)).collect()
            }
            AttrValue::Dense { data: DenseData::Ints(v), .. } => v.iter().map(|&n| i64::try_from(n).ok()).collect(),
            // one value for the whole shape
            AttrValue::Dense { data: DenseData::Splat(one), .. } => {
                let AttrValue::Int(id, _) = &**one else { return None };
                let n = rw.module().integer(*id)?.to_i64()?;
                let (dims, _) = tensor(rw, *rw.results(def).first()?)?;
                let count: i64 = static_dims(&dims)?.iter().product();
                Some(vec![n; count as usize])
            }
            _ => None,
        },
        "tensor.splat" => {
            let one = i64::try_from(rw.m().const_int(rw.module().op(def).operands.first()?.value)?).ok()?;
            let (dims, _) = tensor(rw, *rw.results(def).first()?)?;
            let count: i64 = static_dims(&dims)?.iter().product();
            Some(vec![one; count as usize])
        }
        "tensor.from_elements" => rw.module().op(def).operands.iter().map(|u| rw.m().const_int(u.value).and_then(|n| i64::try_from(n).ok())).collect(),
        _ => None,
    }
}

fn slice(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let x = *operands.first()?;
    let start = static_ints(rw, *operands.get(1)?)?;
    let (_, elem) = tensor(rw, x)?;
    generate(rw, op, x, move |b, ivs, _| {
        let mut args = vec![x];
        for (d, &iv) in ivs.iter().enumerate() {
            let s = b.index_const(*start.get(d)?);
            args.push(index_binary(b, "arith.addi", iv, s));
        }
        Some(b.make(OpSpec::new("tensor.extract").operands(&args).result(elem)))
    })
}

/// `tosa.pad %x, %padding, %value`: the padding is `[low0, high0, low1, high1, …]`.
fn pad(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let x = *operands.first()?;
    let padding = static_ints(rw, *operands.get(1)?)?;
    let fill = operands.get(2).copied();
    let (in_dims, elem) = tensor(rw, x)?;
    let sizes = static_dims(&in_dims)?;
    let float = is_float(rw, elem);
    generate(rw, op, x, move |b, ivs, _| {
        let i1 = b.rw.ctx().intern_type(Type::Integer(1));
        let mut inside: Option<ValueId> = None;
        let mut args = vec![x];
        for (d, &iv) in ivs.iter().enumerate() {
            let low = b.index_const(*padding.get(2 * d)?);
            let shifted = index_binary(b, "arith.subi", iv, low);
            let (zero, last) = (b.index_const(0), b.index_const(sizes[d] - 1));
            let held = {
                let above = index_binary(b, "arith.maxsi", shifted, zero);
                index_binary(b, "arith.minsi", above, last)
            };
            args.push(held);
            // inside when the clamped position is the position itself
            let text = b.rw.module().intern_string("eq");
            let p = b.rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
            let same = b.make(OpSpec::new("arith.cmpi").operands(&[held, shifted]).result(i1).attr("predicate", p));
            inside = Some(match inside {
                None => same,
                Some(p) => b.make(OpSpec::new("arith.andi").operands(&[p, same]).result(i1)),
            });
        }
        let value = b.make(OpSpec::new("tensor.extract").operands(&args).result(elem));
        let outside = match fill {
            Some(f) => {
                let zero = b.index_const(0);
                let (fd, _) = tensor(b.rw, f)?;
                let mut at = vec![f];
                at.extend(std::iter::repeat(zero).take(fd.len()));
                b.make(OpSpec::new("tensor.extract").operands(&at).result(elem))
            }
            None => {
                if float {
                    b.float_const(0, 0, elem)
                } else {
                    b.int_const(0, elem)
                }
            }
        };
        Some(b.make(OpSpec::new("arith.select").operands(&[inside?, value, outside]).result(elem)))
    })
}

fn tile(rw: &mut Rw, op: OpId) -> Option<()> {
    let x = *operands_of(rw, op).first()?;
    let (dims, elem) = tensor(rw, x)?;
    let sizes = static_dims(&dims)?;
    generate(rw, op, x, move |b, ivs, _| {
        let mut args = vec![x];
        for (d, &iv) in ivs.iter().enumerate() {
            let n = b.index_const(sizes[d]);
            args.push(index_binary(b, "arith.remui", iv, n));
        }
        Some(b.make(OpSpec::new("tensor.extract").operands(&args).result(elem)))
    })
}

fn reverse(rw: &mut Rw, op: OpId) -> Option<()> {
    let x = *operands_of(rw, op).first()?;
    let axis = axis(rw, op)?;
    let (dims, elem) = tensor(rw, x)?;
    let sizes = static_dims(&dims)?;
    generate(rw, op, x, move |b, ivs, _| {
        let mut args = vec![x];
        for (d, &iv) in ivs.iter().enumerate() {
            args.push(if d == axis {
                let last = b.index_const(sizes[d] - 1);
                index_binary(b, "arith.subi", last, iv)
            } else {
                iv
            });
        }
        Some(b.make(OpSpec::new("tensor.extract").operands(&args).result(elem)))
    })
}

/// `values[n, k, c]` read at `indices[n, w]`: `out[n, w, c]`.
fn gather(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let (values, indices) = (*operands.first()?, *operands.get(1)?);
    let (_, elem) = tensor(rw, values)?;
    let (_, idx_elem) = tensor(rw, indices)?;
    generate(rw, op, values, move |b, ivs, _| {
        let [n, w, c] = <[ValueId; 3]>::try_from(ivs.to_vec()).ok()?;
        let raw = b.make(OpSpec::new("tensor.extract").operands(&[indices, n, w]).result(idx_elem));
        let index = b.index;
        let k = b.make(OpSpec::new("arith.index_cast").operand(raw).result(index));
        Some(b.make(OpSpec::new("tensor.extract").operands(&[values, n, k, c]).result(elem)))
    })
}

/// `tosa.argmax` / `tosa.argmin`: the first position along `axis` of the largest (smallest) element.
fn arg(rw: &mut Rw, op: OpId, max: bool) -> Option<()> {
    let x = *operands_of(rw, op).first()?;
    let axis = axis(rw, op)?;
    let (_, elem) = tensor(rw, x)?;
    let (_, out_elem) = tensor(rw, *rw.results(op).first()?)?;
    let float = is_float(rw, elem);
    generate(rw, op, x, move |b, ivs, _| {
        let n = size_of(b, x, axis)?;
        let start = b.index_const(0);
        let ivs = ivs.to_vec();
        let found = fold(b, n, start, b.index, move |ib, k, best| {
            // the output has no `axis`: its positions fill the other input dimensions
            let mut at_k = vec![x];
            let mut at_best = vec![x];
            let mut rest = ivs.iter();
            for d in 0..=ivs.len() {
                if d == axis {
                    at_k.push(k);
                    at_best.push(best);
                } else if let Some(&iv) = rest.next() {
                    at_k.push(iv);
                    at_best.push(iv);
                }
            }
            let current = ib.make(OpSpec::new("tensor.extract").operands(&at_k).result(elem));
            let top = ib.make(OpSpec::new("tensor.extract").operands(&at_best).result(elem));
            let i1 = ib.rw.ctx().intern_type(Type::Integer(1));
            let (name, predicate) = match (float, max) {
                (true, true) => ("arith.cmpf", "ogt"),
                (true, false) => ("arith.cmpf", "olt"),
                (false, true) => ("arith.cmpi", "sgt"),
                (false, false) => ("arith.cmpi", "slt"),
            };
            let text = ib.rw.module().intern_string(predicate);
            let p = ib.rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
            let better = ib.make(OpSpec::new(name).operands(&[current, top]).result(i1).attr("predicate", p));
            let index = ib.index;
            Some(ib.make(OpSpec::new("arith.select").operands(&[better, k, best]).result(index)))
        })?;
        Some(b.make(OpSpec::new("arith.index_cast").operand(found).result(out_elem)))
    })
}
