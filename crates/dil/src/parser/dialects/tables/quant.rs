//! `quant` with per-layer `!quant.uniform<storage:expressed, scale[:zero_point]>`: the type is its storage integer (`!quant.uniform<i8:f32, 0.5:10>` is an `i8`), and the
//! conversions are arithmetic on it. `quant.qcast` is `clamp(round(x / scale) + zero_point)` converted to the integer, `quant.dcast` is
//! `(q - zero_point) * scale`, and `quant.scast` between a quantized type and its storage is nothing. A scale and a zero point are read from the type where the op is
//! written, and kept on the op (`scale`, `zero_point`, `storage_min`, `storage_max`, `unsigned`). Per-channel and sub-channel types are known, not lowered.
//!
//! ```text
//! %q = quant.qcast %x : f32 to !quant.uniform<i8:f32, 0.5:10>
//! %y = quant.dcast %q : !quant.uniform<i8:f32, 0.5:10> to f32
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
        types::Type,
    },
    rewrite::{OpSpec, PatternSet},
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
        types: Some((&["quant.uniform"], builtin)),
    }
}

/// What a per-layer quantized type says.
struct Uniform {
    bits: u32,
    unsigned: bool,
    min: Option<i64>,
    max: Option<i64>,
    scale: String,
    zero_point: i64,
}

/// `<i8:f32,0.5:10>`, `<u16<0:1023>:f32,1.23:512>` (no spaces, as the converter reads a type's body).
fn uniform(text: &str) -> Option<Uniform> {
    let inner = text.strip_prefix('<')?.strip_suffix('>')?;
    // the storage, up to the first `:` outside a `<…>`
    let mut depth = 0;
    let mut storage_end = None;
    for (i, c) in inner.char_indices() {
        match c {
            '<' => depth += 1,
            '>' => depth -= 1,
            ':' if depth == 0 => {
                storage_end = Some(i);
                break;
            }
            _ => {}
        }
    }
    let storage = &inner[..storage_end?];
    let rest = &inner[storage_end? + 1..];
    let (name, range) = match storage.split_once('<') {
        Some((n, r)) => (n, Some(r.trim_end_matches('>'))),
        None => (storage, None),
    };
    let unsigned = name.starts_with('u');
    let bits: u32 = name.get(1..)?.parse().ok()?;
    let (min, max) = match range.and_then(|r| r.split_once(':')) {
        Some((a, b)) => (a.parse().ok(), b.parse().ok()),
        None => (None, None),
    };
    // `f32,0.5:10`: the expressed type, then the scale; a per-channel type has `:axis` and `{…}`
    let (_expressed, params) = rest.split_once(',')?;
    if rest.contains('{') || _expressed.contains(':') {
        return None;
    }
    let (scale, zero) = match params.split_once(':') {
        Some((s, z)) => (s, z.parse().ok()?),
        None => (params, 0),
    };
    scale.parse::<f64>().ok()?;
    Some(Uniform { bits, unsigned, min, max, scale: scale.to_owned(), zero_point: zero })
}

fn builtin(name: &str, _params: &[TypeId], text: &str) -> Option<Builtin> {
    if name != "quant.uniform" {
        return None;
    }
    // per-channel types keep their storage too: only the ops that need the parameters refuse them
    let inner = text.strip_prefix('<')?;
    let storage = inner.split([':', '<']).next()?;
    let bits: u32 = storage.get(1..)?.parse().ok()?;
    Some(Builtin::New(Type::Integer(bits)))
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
    if let Some(u) = quantized.as_deref().and_then(uniform) {
        let scale = cx.str_attr(&u.scale);
        cx.set_attr("scale", scale);
        let zp = cx.str_attr(&u.zero_point.to_string());
        cx.set_attr("zero_point", zp);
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

fn text_attr(rw: &crate::parser::rewrite::Rewriter<'_, '_>, op: crate::parser::ir::ids::OpId, key: &str) -> Option<String> {
    match rw.m().attr(op, key)? {
        AttrValue::Str(id, _) => Some(rw.module().get_string(*id).to_owned()),
        _ => None,
    }
}

fn float_const(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, op: crate::parser::ir::ids::OpId, text: &str, ty: TypeId) -> Option<ValueId> {
    let f: f64 = text.parse().ok()?;
    let shown = format!("{f}");
    let (whole, frac) = shown.split_once('.').unwrap_or((&shown, ""));
    let digits: rug::Integer = format!("{whole}{frac}").parse().ok()?;
    let real = dark_lang_common::value_store::Real::new(digits, rug::Integer::from(-(frac.len() as i64)), true);
    let id = rw.module().buf.value_store.intern_real(real);
    let inner = rw.ctx().intern_attr(AttrValue::Real(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
    Some(rw.constant(op, typed, ty))
}

fn patterns(set: &mut PatternSet) {
    set.on("quant.qcast").named("quant-to-arith").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        let float = rw.module().value(x).ty;
        let stored = rw.module().value(*rw.results(op).first()?).ty;
        let bits = match rw.ctx().get_type(stored.base())? {
            Type::Integer(n) => *n,
            _ => return None,
        };
        let unsigned = rw.m().attr(op, "unsigned").is_some();
        let scale = text_attr(rw, op, "scale")?;
        let zero = text_attr(rw, op, "zero_point").unwrap_or_else(|| "0".to_owned());
        let (lo, hi): (i64, i64) = if unsigned { (0, (1i128 << bits).min(i64::MAX as i128) as i64 - 1) } else { (-(1i64 << (bits - 1).min(62)), (1i64 << (bits - 1).min(62)) - 1) };
        let lo = text_attr(rw, op, "storage_min").and_then(|t| t.parse().ok()).unwrap_or(lo);
        let hi = text_attr(rw, op, "storage_max").and_then(|t| t.parse().ok()).unwrap_or(hi);
        let scale = float_const(rw, op, &scale, float)?;
        let zero = float_const(rw, op, &zero, float)?;
        let (lo, hi) = (float_const(rw, op, &lo.to_string(), float)?, float_const(rw, op, &hi.to_string(), float)?);
        let step = |rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, name: &'static str, a: &[ValueId], ty: TypeId| {
            let made = rw.create_before(op, OpSpec::new(name).operands(a).result(ty));
            rw.results(made)[0]
        };
        let scaled = step(rw, "arith.divf", &[x, scale], float);
        let rounded = step(rw, "math.roundeven", &[scaled], float);
        let shifted = step(rw, "arith.addf", &[rounded, zero], float);
        let low = step(rw, "arith.maximumf", &[shifted, lo], float);
        let held = step(rw, "arith.minimumf", &[low, hi], float);
        rw.replace_with(op, OpSpec::new(if unsigned { "arith.fptoui" } else { "arith.fptosi" }).operand(held).result(stored))
    });
    set.on("quant.dcast").named("quant-to-arith").run(|rw, op| {
        let [q] = rw.operands::<1>(op)?;
        let float = rw.module().value(*rw.results(op).first()?).ty;
        let unsigned = rw.m().attr(op, "unsigned").is_some();
        let scale = text_attr(rw, op, "scale")?;
        let zero = text_attr(rw, op, "zero_point").unwrap_or_else(|| "0".to_owned());
        let scale = float_const(rw, op, &scale, float)?;
        let zero = float_const(rw, op, &zero, float)?;
        let convert = rw.create_before(op, OpSpec::new(if unsigned { "arith.uitofp" } else { "arith.sitofp" }).operand(q).result(float));
        let value = rw.results(convert)[0];
        let shifted = rw.create_before(op, OpSpec::new("arith.subf").operands(&[value, zero]).result(float));
        let shifted = rw.results(shifted)[0];
        rw.replace_with(op, OpSpec::new("arith.mulf").operands(&[shifted, scale]).result(float))
    });
    set.on("quant.scast").named("quant-to-arith").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        if rw.module().value(x).ty != rw.module().value(*rw.results(op).first()?).ty {
            return None;
        }
        rw.replace(op, &[x])
    });
}

