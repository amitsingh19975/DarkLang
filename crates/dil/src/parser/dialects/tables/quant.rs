//! `quant`: a quantized type is its storage integer (`!quant.uniform<i8:f32, 0.5:10>` is an `i8`, `!quant.any<i8<-8:7>:f32>` too, and
//! `!quant.calibrated<f32<-0.5:0.5>>` is the `f32` it expresses), and the conversions are arithmetic on it. `quant.qcast` is
//! `clamp(round(x / scale) + zero_point)` converted to the integer, `quant.dcast` is `(q - zero_point) * scale`, and `quant.scast` between quantized types (or one
//! and its storage) is nothing. The parameters are read from the type where the op is written and kept on the op (`scale`, `zero_point`, `storage_min`,
//! `storage_max`, `unsigned`; and `scales`, `zero_points`, `axes` for the tables below). The types are:
//!
//! - per layer, `<i8:f32, 0.5:10>`;
//! - per axis, `<i8:f32:1, {0.5:10, 0.25:5}>`: one scale and zero point for each position along axis 1;
//! - sub-channel, `<i8:f32:{0:2, 1:1}, {{…}, {…}}>`: a table of scales and zero points with a block of 2 along axis 0 and of 1 along axis 1 (`a:b` is axis `a` in
//!   blocks of `b`), row major.
//!
//! The table forms apply to the elements of a tensor (`quant.qcast %t : tensor<2x3xf32> to tensor<2x3x!quant.uniform<…>>`), which are computed by a
//! `tensor.generate` before `bufferize`; per layer works on a scalar or on a tensor.
//!
//! ```text
//! %q = quant.qcast %x : f32 to !quant.uniform<i8:f32, 0.5:10>
//! %y = quant.dcast %q : !quant.uniform<i8:f32, 0.5:10> to f32
//! %t = quant.qcast %v : tensor<2x2xf32> to tensor<2x2x!quant.uniform<i8:f32:1, {0.5:0, 0.25:1}>>
//! ```

use crate::parser::{
    convert::dialect::{ConvertResult, OpConv},
    cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
    ir::{
        attr::AttrValue,
        dialect::dialect::Builtin,
        flags::OpFlags,
        ids::{TypeId, ValueId},
        loc::TokenSpanIndex,
        types::{Dim, FloatKind, Type},
    },
    rewrite::{OpSpec, PatternSet, Rewriter},
};

use super::Hooks;
use crate::lexer::tokens::IrTokenKind::Colon;

pub(super) fn hooks() -> Hooks {
    Hooks {
        parse: Some(parse),
        convert: Some(convert),
        lower: Some(("arith", patterns)),
        exec: None,
        lowered: &["quant.qcast", "quant.dcast", "quant.scast"],
        types: Some((&["quant.uniform", "quant.any", "quant.calibrated"], builtin)),
    }
}

/// What a quantized type says.
struct Params {
    bits: u32,
    unsigned: bool,
    min: Option<i64>,
    max: Option<i64>,
    /// One for the whole tensor, or the table of a per-axis or sub-channel type (row major).
    scales: Vec<String>,
    zeros: Vec<String>,
    /// For a table: the axes it is indexed by, each with the block it is read in.
    axes: Vec<(usize, i64)>,
}

/// The text inside the `<…>` that `text` starts with.
fn balanced(text: &str) -> Option<&str> {
    let mut depth = 0;
    for (i, c) in text.char_indices() {
        match c {
            '<' => depth += 1,
            '>' => {
                depth -= 1;
                if depth == 0 {
                    return text.get(1..i);
                }
            }
            _ => {}
        }
    }
    None
}

/// `s` cut at `sep` where no `<>`, `{}` or `()` is open.
fn split_top(s: &str, sep: char) -> Vec<&str> {
    let (mut depth, mut from, mut out) = (0i32, 0, Vec::new());
    for (i, c) in s.char_indices() {
        match c {
            '<' | '{' | '(' => depth += 1,
            '>' | '}' | ')' => depth -= 1,
            c if c == sep && depth == 0 => {
                out.push(&s[from..i]);
                from = i + 1;
            }
            _ => {}
        }
    }
    out.push(&s[from..]);
    out
}

/// `i8`, `u16<0:1023>`: the storage with its range.
fn storage(text: &str) -> Option<(u32, bool, Option<i64>, Option<i64>)> {
    let (name, range) = match text.split_once('<') {
        Some((n, r)) => (n, Some(r.trim_end_matches('>'))),
        None => (text, None),
    };
    let unsigned = name.starts_with('u');
    let bits: u32 = name.get(1..)?.parse().ok()?;
    let (min, max) = match range.and_then(|r| r.split_once(':')) {
        Some((a, b)) => (a.parse().ok(), b.parse().ok()),
        None => (None, None),
    };
    Some((bits, unsigned, min, max))
}

/// What the type that starts with `<` (the text after `quant.uniform`) says.
fn params(text: &str) -> Option<Params> {
    let text: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    let inner = balanced(&text)?;
    let parts = split_top(inner, ',');
    let fields = split_top(parts.first()?, ':');
    let (bits, unsigned, min, max) = storage(fields.first()?)?;
    let items = |table: &str| -> Option<(Vec<String>, Vec<String>)> {
        let flat: String = table.chars().filter(|c| !matches!(c, '{' | '}')).collect();
        let (mut scales, mut zeros) = (Vec::new(), Vec::new());
        for item in flat.split(',').filter(|i| !i.is_empty()) {
            let (scale, zero) = match item.split_once(':') {
                Some((s, z)) => (s, z),
                None => (item, "0"),
            };
            scale.parse::<f64>().ok()?;
            zero.parse::<i64>().ok()?;
            scales.push(scale.to_owned());
            zeros.push(zero.to_owned());
        }
        Some((scales, zeros))
    };
    let mut axes = Vec::new();
    match fields.len() {
        // `i8:f32,0.5:10`
        2 => {}
        // `i8:f32:1,{…}` and `i8:f32:{0:2,1:1},{…}`
        3 => {
            let spec = fields[2];
            if let Some(list) = spec.strip_prefix('{').and_then(|l| l.strip_suffix('}')) {
                for pair in list.split(',') {
                    let (a, b) = pair.split_once(':')?;
                    axes.push((a.parse().ok()?, b.parse().ok()?));
                }
            } else {
                axes.push((spec.parse().ok()?, 1));
            }
        }
        _ => return None,
    }
    let (scales, zeros) = items(&parts[1..].join(","))?;
    if scales.is_empty() {
        return None;
    }
    Some(Params { bits, unsigned, min, max, scales, zeros, axes })
}

fn builtin(name: &str, _params: &[TypeId], text: &str) -> Option<Builtin> {
    let inner = text.strip_prefix('<')?;
    match name {
        // the other forms keep their storage too: only the ops that need the parameters refuse what they cannot read
        "quant.uniform" | "quant.any" => {
            let storage = inner.split([':', '<']).next()?;
            let bits: u32 = storage.get(1..)?.parse().ok()?;
            Some(Builtin::New(Type::Integer(bits)))
        }
        // `<f32<-0.5:0.5>>`: the type it expresses
        "quant.calibrated" => {
            let kind = match inner.split([':', '<', '>']).next()? {
                "f16" => FloatKind::F16,
                "bf16" => FloatKind::BF16,
                "f32" => FloatKind::F32,
                "f64" => FloatKind::F64,
                _ => return None,
            };
            Some(Builtin::New(Type::Float(kind)))
        }
        _ => None,
    }
}

/// `<…>` as written, up to its closing `>`: the parameters are read from the text of the type.
pub(super) fn parse_type(p: &mut Parser, _name: &str) -> CstParserResult {
    use crate::lexer::tokens::IrTokenKind::{LAngle, RAngle};
    if !p.at(LAngle) {
        return CstParserResult::Skip;
    }
    let m = p.start();
    let mut depth = 0;
    loop {
        if p.at(LAngle) {
            depth += 1;
        } else if p.at(RAngle) {
            depth -= 1;
        }
        p.bump_any();
        if depth == 0 || p.at_eof() {
            break;
        }
    }
    m.complete(p, NodeKind::AttrDialect);
    CstParserResult::Success
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        "quant.qcast" | "quant.dcast" | "quant.scast" => {
            p.value_use();
            p.opt_attr_dict();
            let m = p.start();
            if p.expect(Colon) {
                p.ty();
                p.expect_kw("to");
                p.ty();
            }
            m.complete(p, NodeKind::CastTypeSig);
            CstParserResult::Success
        }
        _ => CstParserResult::Skip,
    }
}

fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    if !matches!(name, "quant.qcast" | "quant.dcast" | "quant.scast") {
        return ConvertResult::Skip;
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    let Some(sign) = cx.find(NodeKind::CastTypeSig) else { return ConvertResult::Success };
    let nodes = cx.children(sign);
    let texts: Vec<String> = nodes.iter().map(|&n| cx.text_of(n)).collect();
    let types: Vec<TypeId> = nodes.iter().map(|&n| cx.ty(n)).collect();
    let [src, dst] = types.as_slice() else { return ConvertResult::Success };
    // the parameters are on the quantized side
    let quantized = texts.iter().find_map(|t| t.find("quant.uniform").map(|i| t[i + "quant.uniform".len()..].to_owned()));
    if let Some(u) = quantized.as_deref().and_then(params) {
        let scale = cx.str_attr(&u.scales[0]);
        cx.set_attr("scale", scale);
        let zp = cx.str_attr(&u.zeros[0]);
        cx.set_attr("zero_point", zp);
        if !u.axes.is_empty() || u.scales.len() > 1 {
            let scales = cx.str_attr(&u.scales.join(","));
            cx.set_attr("scales", scales);
            let zeros = cx.str_attr(&u.zeros.join(","));
            cx.set_attr("zero_points", zeros);
            let axes = cx.str_attr(&u.axes.iter().map(|(a, b)| format!("{a}:{b}")).collect::<Vec<_>>().join(","));
            cx.set_attr("axes", axes);
        }
        if let Some(m) = u.min {
            let a = cx.str_attr(&m.to_string());
            cx.set_attr("storage_min", a);
        }
        if let Some(m) = u.max {
            let a = cx.str_attr(&m.to_string());
            cx.set_attr("storage_max", a);
        }
        let _ = u.bits;
        if u.unsigned {
            let flag = cx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
            cx.set_attr("unsigned", flag);
        }
    }
    if let Some(u) = cx.find(NodeKind::ValueUse) {
        cx.operand(u, Some(*src));
    }
    cx.results(&[*dst]);
    cx.add_flags(OpFlags::PURE);
    ConvertResult::Success
}

fn text_attr(rw: &Rewriter<'_, '_>, op: crate::parser::ir::ids::OpId, key: &str) -> Option<String> {
    match rw.m().attr(op, key)? {
        AttrValue::Str(id, _) => Some(rw.module().get_string(*id).to_owned()),
        _ => None,
    }
}

/// Where the ops of a formula go: before `anchor`, or at the end of the body of a `tensor.generate`.
struct Place<'r, 'a, 'b> {
    rw: &'r mut Rewriter<'a, 'b>,
    anchor: crate::parser::ir::ids::OpId,
    block: Option<crate::parser::ir::ids::BlockId>,
}

impl Place<'_, '_, '_> {
    fn make(&mut self, spec: OpSpec) -> ValueId {
        let made = match self.block {
            Some(b) => self.rw.create_at_end(b, spec),
            None => self.rw.create_before(self.anchor, spec),
        };
        self.rw.results(made)[0]
    }

    fn constant(&mut self, attr: AttrValue, ty: TypeId) -> ValueId {
        let inner = self.rw.ctx().intern_attr(attr);
        let typed = self.rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
        self.make(OpSpec::new("arith.constant").result(ty).attr("value", typed))
    }

    fn real(&mut self, text: &str, ty: TypeId) -> Option<ValueId> {
        let f: f64 = text.parse().ok()?;
        let shown = format!("{f}");
        let (whole, frac) = shown.split_once('.').unwrap_or((&shown, ""));
        let digits: rug::Integer = format!("{whole}{frac}").parse().ok()?;
        let real = dark_lang_common::value_store::Real::new(digits, rug::Integer::from(-(frac.len() as i64)), true);
        let id = self.rw.module().buf.value_store.intern_real(real);
        Some(self.constant(AttrValue::Real(id, TokenSpanIndex::INVALID), ty))
    }

    fn int(&mut self, n: i128, ty: TypeId) -> ValueId {
        let id = self.rw.module().intern_int(n);
        self.constant(AttrValue::Int(id, TokenSpanIndex::INVALID), ty)
    }

    fn step(&mut self, name: &'static str, args: &[ValueId], ty: TypeId) -> ValueId {
        self.make(OpSpec::new(name).operands(args).result(ty))
    }
}

/// What an op's attributes say, ready to compute with.
struct Formula {
    scales: Vec<String>,
    zeros: Vec<String>,
    axes: Vec<(usize, i64)>,
    unsigned: bool,
    lo: i64,
    hi: i64,
}

fn formula(rw: &Rewriter<'_, '_>, op: crate::parser::ir::ids::OpId, stored: TypeId) -> Option<Formula> {
    let bits = match rw.ctx().get_type(stored.base())? {
        Type::Integer(n) => *n,
        _ => return None,
    };
    let unsigned = rw.m().attr(op, "unsigned").is_some();
    let list = |key: &str, single: &str| -> Option<Vec<String>> {
        Some(match text_attr(rw, op, key) {
            Some(t) => t.split(',').map(str::to_owned).collect(),
            None => vec![text_attr(rw, op, single).unwrap_or_else(|| "0".to_owned())],
        })
    };
    let scales = match text_attr(rw, op, "scales") {
        Some(t) => t.split(',').map(str::to_owned).collect(),
        None => vec![text_attr(rw, op, "scale")?],
    };
    let zeros = list("zero_points", "zero_point")?;
    let axes = text_attr(rw, op, "axes")
        .map(|t| t.split(',').filter(|p| !p.is_empty()).filter_map(|p| p.split_once(':').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))).collect())
        .unwrap_or_default();
    let (lo, hi): (i64, i64) = if unsigned { (0, (1i128 << bits).min(i64::MAX as i128) as i64 - 1) } else { (-(1i64 << (bits - 1).min(62)), (1i64 << (bits - 1).min(62)) - 1) };
    let lo = text_attr(rw, op, "storage_min").and_then(|t| t.parse().ok()).unwrap_or(lo);
    let hi = text_attr(rw, op, "storage_max").and_then(|t| t.parse().ok()).unwrap_or(hi);
    Some(Formula { scales, zeros, axes, unsigned, lo, hi })
}

/// The value of `table` (constants of `ty`) at the position `offset` (an `index`, or none for a table of one).
fn pick(p: &mut Place<'_, '_, '_>, table: &[String], offset: Option<ValueId>, ty: TypeId) -> Option<ValueId> {
    let index = p.rw.ctx().intern_type(Type::Index);
    let i1 = p.rw.ctx().intern_type(Type::Integer(1));
    let mut value = p.real(table.last()?, ty)?;
    let Some(offset) = offset else { return p.real(table.first()?, ty) };
    for (i, entry) in table.iter().enumerate().rev().skip(1) {
        let at = p.int(i as i128, index);
        let text = p.rw.module().intern_string("eq");
        let pred = p.rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
        let hit = p.make(OpSpec::new("arith.cmpi").operands(&[offset, at]).result(i1).attr("predicate", pred));
        let here = p.real(entry, ty)?;
        value = p.step("arith.select", &[hit, here, value], ty);
    }
    Some(value)
}

fn quantize(p: &mut Place<'_, '_, '_>, f: &Formula, x: ValueId, float: TypeId, stored: TypeId, offset: Option<ValueId>) -> Option<ValueId> {
    let scale = pick(p, &f.scales, offset, float)?;
    let zero = pick(p, &f.zeros, offset, float)?;
    let lo = p.real(&f.lo.to_string(), float)?;
    let hi = p.real(&f.hi.to_string(), float)?;
    let scaled = p.step("arith.divf", &[x, scale], float);
    let rounded = p.step("math.roundeven", &[scaled], float);
    let shifted = p.step("arith.addf", &[rounded, zero], float);
    let low = p.step("arith.maximumf", &[shifted, lo], float);
    let held = p.step("arith.minimumf", &[low, hi], float);
    Some(p.step(if f.unsigned { "arith.fptoui" } else { "arith.fptosi" }, &[held], stored))
}

fn dequantize(p: &mut Place<'_, '_, '_>, f: &Formula, q: ValueId, float: TypeId, offset: Option<ValueId>) -> Option<ValueId> {
    let scale = pick(p, &f.scales, offset, float)?;
    let zero = pick(p, &f.zeros, offset, float)?;
    let value = p.step(if f.unsigned { "arith.uitofp" } else { "arith.sitofp" }, &[q], float);
    let shifted = p.step("arith.subf", &[value, zero], float);
    Some(p.step("arith.mulf", &[shifted, scale], float))
}

fn patterns(set: &mut PatternSet) {
    set.on("quant.qcast").named("quant-to-arith").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        let float = rw.module().value(x).ty;
        let stored = rw.module().value(*rw.results(op).first()?).ty;
        let f = formula(rw, op, stored)?;
        if !f.axes.is_empty() {
            return None;
        }
        let mut p = Place { rw, anchor: op, block: None };
        let q = quantize(&mut p, &f, x, float, stored, None)?;
        p.rw.replace(op, &[q])
    });
    set.on("quant.dcast").named("quant-to-arith").run(|rw, op| {
        let [q] = rw.operands::<1>(op)?;
        let float = rw.module().value(*rw.results(op).first()?).ty;
        let stored = rw.module().value(q).ty;
        let f = formula(rw, op, stored)?;
        if !f.axes.is_empty() {
            return None;
        }
        let mut p = Place { rw, anchor: op, block: None };
        let y = dequantize(&mut p, &f, q, float, None)?;
        p.rw.replace(op, &[y])
    });
    set.on("quant.scast").named("quant-to-arith").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        if rw.module().value(x).ty != rw.module().value(*rw.results(op).first()?).ty {
            return None;
        }
        rw.replace(op, &[x])
    });
}

/// The ops over tensors, before `bufferize`: the elements are computed by a `tensor.generate`, each with the scale of its position along the table's axes.
pub fn lowering() -> PatternSet {
    use super::tosa::{generate, tensor};
    let mut set = PatternSet::new();
    // a cast between quantized types of one storage is the same tensor
    set.on("quant.scast").named("quant-tensor-scast").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        tensor(rw, x)?;
        if rw.module().value(x).ty != rw.module().value(*rw.results(op).first()?).ty {
            return None;
        }
        rw.replace(op, &[x])
    });
    for (name, quantizing) in [("quant.qcast", true), ("quant.dcast", false)] {
        set.on(name).named("quant-tensor-to-generate").run(move |rw, op| {
            let [src] = rw.operands::<1>(op)?;
            let result = *rw.results(op).first()?;
            let (src_dims, src_elem) = tensor(rw, src)?;
            let (_, out_elem) = tensor(rw, result)?;
            let (float, stored) = if quantizing { (src_elem, out_elem) } else { (out_elem, src_elem) };
            let f = formula(rw, op, stored)?;
            // the number of entries of the table along each of its axes
            let mut extents = Vec::new();
            for &(axis, block) in &f.axes {
                let n = match src_dims.get(axis)? {
                    Dim::Fixed(n) => i64::try_from(*n).ok()?,
                    _ => return None,
                };
                extents.push((n + block - 1) / block);
            }
            if !f.axes.is_empty() && extents.iter().product::<i64>() != i64::try_from(f.scales.len()).ok()? {
                return None;
            }
            generate(rw, op, src, move |b, ivs, out| {
                let index = b.index;
                let x = b.load(src, out, ivs)?;
                let mut offset: Option<ValueId> = None;
                for (k, &(axis, block)) in f.axes.iter().enumerate() {
                    let mut j = ivs[axis];
                    if block > 1 {
                        let n = b.int_const(i128::from(block), index);
                        j = b.make(OpSpec::new("arith.divui").operands(&[j, n]).result(index));
                    }
                    offset = Some(match offset {
                        None => j,
                        Some(o) => {
                            let n = b.int_const(i128::from(extents[k]), index);
                            let scaled = b.make(OpSpec::new("arith.muli").operands(&[o, n]).result(index));
                            b.make(OpSpec::new("arith.addi").operands(&[scaled, j]).result(index))
                        }
                    });
                }
                let mut p = Place { rw: &mut *b.rw, anchor: op, block: Some(b.block) };
                if quantizing { quantize(&mut p, &f, x, float, stored, offset) } else { dequantize(&mut p, &f, x, float, offset) }
            })
        });
    }
    set
}
