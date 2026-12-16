//! The `complex` dialect: complex numbers as MLIR writes them. A `complex<T>` is its real and imaginary parts, one after the other, in memory and in
//! the VM (a struct of two). The VM computes in `f64` and rounds each part to `T`. Not here: `complex.bitcast` (what it is depends on the target's
//! layout of `complex`) and the `fastmath` flags (they are kept as attributes and ignored).
//!
//! ```text
//! %z = complex.create %re, %im : complex<f32>        %x = complex.re %z : complex<f32>
//! %c = complex.constant [1.0 : f32, 2.0 : f32] : complex<f32>
//! %s = complex.add %a, %b : complex<f32>             (sub mul div pow atan2)
//! %n = complex.neg %a : complex<f32>                 (conj cos sin tan tanh exp expm1 log log1p sqrt rsqrt sign)
//! %m = complex.abs %a : complex<f32>                 (angle) -> f32
//! %e = complex.eq %a, %b : complex<f32>              (neq) -> i1
//! %p = complex.powi %a, %n : complex<f32>, i32
//! ```

use std::sync::Arc;

use crate::{
    parser::{
        convert::dialect::{ConvertResult, IrConverter, OpConv},
        cst::{
            dialect::{CstParserResult, IrCstParser},
            node::NodeKind,
            parser::Parser,
        },
        ir::{
            dialect::{dialect::IrDialect, match_rule::MatchRule},
            flags::OpFlags,
            ids::{OpId, TypeId},
            types::{FloatKind, Type},
        },
    },
    vm::{Flow, Value, VmFrame, num},
};

type C = (f64, f64);

const ALL: &[&str] = &[
    "complex.add",
    "complex.sub",
    "complex.mul",
    "complex.div",
    "complex.pow",
    "complex.atan2",
    "complex.neg",
    "complex.conj",
    "complex.cos",
    "complex.sin",
    "complex.tan",
    "complex.tanh",
    "complex.exp",
    "complex.expm1",
    "complex.log",
    "complex.log1p",
    "complex.sqrt",
    "complex.rsqrt",
    "complex.sign",
    "complex.abs",
    "complex.angle",
    "complex.re",
    "complex.im",
    "complex.eq",
    "complex.neq",
    "complex.create",
    "complex.constant",
    "complex.powi",
];

const BINARY: &[&str] = &["add", "sub", "mul", "div", "pow", "atan2"];
const UNARY: &[&str] = &[
    "neg", "conj", "cos", "sin", "tan", "tanh", "exp", "expm1", "log", "log1p", "sqrt", "rsqrt", "sign",
];
const TO_REAL: &[&str] = &["abs", "angle", "re", "im"];
const TO_BOOL: &[&str] = &["eq", "neq"];

fn kind_of(name: &str) -> Option<&'static str> {
    let op = name.strip_prefix("complex.")?;
    let find = |list: &[&'static str], k: &'static str| list.iter().find(|n| **n == op).map(|_| k);
    find(BINARY, "binary")
        .or_else(|| find(UNARY, "unary"))
        .or_else(|| find(TO_REAL, "to_real"))
        .or_else(|| find(TO_BOOL, "to_bool"))
        .or_else(|| ["create", "constant", "powi"].iter().find(|n| **n == op).map(|n| *n))
}

#[derive(Debug, Default)]
pub struct ComplexDialect;

impl IrCstParser for ComplexDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match kind_of(name) {
            None => return CstParserResult::Skip,
            Some("constant") => {
                p.opt_attr_dict();
                p.attr_value();
                p.colon_type();
            }
            Some(_) => {
                p.operands();
                p.opt_attr_dict();
                // `: complex<f32>`, and for `powi` the exponent type after a comma
                p.colon_type();
                if p.eat(crate::lexer::Tok::Comma) {
                    p.ty();
                }
            }
        }
        CstParserResult::Success
    }
}

fn element(cx: &OpConv, ty: TypeId) -> Option<TypeId> {
    match cx.type_of(ty)? {
        Type::Complex(inner) => Some(inner),
        _ => None,
    }
}

impl IrConverter for ComplexDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        let Some(kind) = kind_of(name) else {
            return ConvertResult::Skip;
        };
        let at = cx.at();
        let i1 = cx.intern_type(Type::Integer(1));
        let tys = cx.colon_types();
        let Some(&ty) = tys.first() else {
            return ConvertResult::Success;
        };
        let Some(inner) = element(cx, ty) else {
            cx.unsupported(at, "a type that is not `complex<T>`");
            return ConvertResult::Success;
        };
        if let Some(dict) = cx.find(NodeKind::AttrDict) {
            cx.attrs_from(dict);
        }
        if kind == "constant" {
            if let Some(node) = cx.find(NodeKind::AttrValue) {
                let value = cx.attr(node);
                cx.set_attr("value", value);
            }
            cx.results(&[ty]);
            cx.add_flags(OpFlags::PURE | OpFlags::IS_CONST);
            return ConvertResult::Success;
        }
        if let Some(list) = cx.find(NodeKind::OperandList) {
            let uses: Vec<_> = cx
                .children(list)
                .into_iter()
                .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
                .collect();
            for (i, u) in uses.into_iter().enumerate() {
                let want = match (kind, name, i) {
                    ("create", _, _) => Some(inner),
                    (_, "complex.powi", 1) => tys.get(1).copied(),
                    _ => Some(ty),
                };
                cx.operand(u, want);
            }
        }
        let result = match kind {
            "to_real" => inner,
            "to_bool" => i1,
            _ => ty,
        };
        let result = if name == "complex.re" || name == "complex.im" { inner } else { result };
        cx.results(&[result]);
        cx.add_flags(OpFlags::PURE);
        ConvertResult::Success
    }
}

impl IrDialect for ComplexDialect {
    fn name(&self) -> &'static str {
        "complex"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("complex.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        ALL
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

    fn vm_exec(&self, frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
        exec(frame, op)
    }
}

impl crate::parser::ir::dialect::lsp::DialectLsp for ComplexDialect {
    fn hover_op(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _op: OpId,
        op_name: &str,
    ) -> Option<String> {
        let doc = match kind_of(op_name)? {
            "binary" => "Binary arithmetic operation on two `complex<T>` values returning `complex<T>`.",
            "unary" => "Unary function on a `complex<T>` value returning `complex<T>`.",
            "to_real" => "Extracts a real scalar component (`re`, `im`, `abs`, or `angle`) from `complex<T>`.",
            "to_bool" => "Compares two `complex<T>` values, returning `i1`.",
            "create" => "Constructs a `complex<T>` from real and imaginary scalar parts: `complex.create %re, %im : complex<T>`.",
            "constant" => "Materializes a constant `complex<T>`: `complex.constant [re, im] : complex<T>`.",
            "powi" => "Raises a `complex<T>` to an integer power: `complex.powi %z, %n : complex<T>, i32`.",
            _ => return None,
        };
        Some(doc.to_owned())
    }

    fn signature_help(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
    ) -> Option<crate::parser::ir::dialect::lsp::LspSignature> {
        use crate::parser::ir::dialect::lsp::{
            LspSignature, active_comma_index, line_op_and_rest,
        };
        let (op, rest) = line_op_and_rest(line_prefix)?;
        if rest.is_empty() {
            return None;
        }
        let (label, params): (String, &[&str]) = match kind_of(op)? {
            "binary" => (format!("{op} %lhs, %rhs : complex<T>"), &["%lhs", "%rhs"]),
            "unary" | "to_real" => (format!("{op} %z : complex<T>"), &["%z"]),
            "to_bool" => (format!("{op} %lhs, %rhs : complex<T>"), &["%lhs", "%rhs"]),
            "create" => ("complex.create %re, %im : complex<T>".into(), &["%re", "%im"]),
            "constant" => ("complex.constant [re : T, im : T] : complex<T>".into(), &["[re, im]"]),
            "powi" => ("complex.powi %base, %exp : complex<T>, <int>".into(), &["%base", "%exp"]),
            _ => return None,
        };
        let active = active_comma_index(rest).min(params.len().saturating_sub(1) as u32);
        Some(LspSignature {
            label,
            documentation: None,
            parameters: params.iter().map(|s| (*s).to_owned()).collect(),
            active_parameter: Some(active),
        })
    }
}

// MARK: Arithmetic

fn mul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn div(a: C, b: C) -> C {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

fn exp(a: C) -> C {
    let m = a.0.exp();
    (m * a.1.cos(), m * a.1.sin())
}

fn log(a: C) -> C {
    (a.0.hypot(a.1).ln(), a.1.atan2(a.0))
}

fn sqrt(a: C) -> C {
    let r = a.0.hypot(a.1);
    let re = ((r + a.0) / 2.0).sqrt();
    let im = ((r - a.0) / 2.0).sqrt();
    (re, if a.1 < 0.0 { -im } else { im })
}

fn sin(a: C) -> C {
    (a.0.sin() * a.1.cosh(), a.0.cos() * a.1.sinh())
}

fn cos(a: C) -> C {
    (a.0.cos() * a.1.cosh(), -(a.0.sin() * a.1.sinh()))
}

fn tanh(a: C) -> C {
    // tanh(x + iy) = (sinh 2x + i sin 2y) / (cosh 2x + cos 2y)
    let d = (2.0 * a.0).cosh() + (2.0 * a.1).cos();
    ((2.0 * a.0).sinh() / d, (2.0 * a.1).sin() / d)
}

fn pow(a: C, b: C) -> C {
    if a == (0.0, 0.0) {
        return if b == (0.0, 0.0) { (1.0, 0.0) } else { (0.0, 0.0) };
    }
    exp(mul(b, log(a)))
}

fn apply(name: &str, args: &[C]) -> Result<C, String> {
    let a = args[0];
    Ok(match name {
        "add" => (a.0 + args[1].0, a.1 + args[1].1),
        "sub" => (a.0 - args[1].0, a.1 - args[1].1),
        "mul" => mul(a, args[1]),
        "div" => div(a, args[1]),
        "pow" => pow(a, args[1]),
        // the argument of the quotient, as a real
        "atan2" => (a.1.atan2(a.0).atan2(args[1].0), 0.0),
        "neg" => (-a.0, -a.1),
        "conj" => (a.0, -a.1),
        "exp" => exp(a),
        "expm1" => {
            let e = exp(a);
            (e.0 - 1.0, e.1)
        }
        "log" => log(a),
        "log1p" => log((a.0 + 1.0, a.1)),
        "sqrt" => sqrt(a),
        "rsqrt" => div((1.0, 0.0), sqrt(a)),
        "sin" => sin(a),
        "cos" => cos(a),
        "tan" => div(sin(a), cos(a)),
        "tanh" => tanh(a),
        "sign" => {
            let m = a.0.hypot(a.1);
            if m == 0.0 { (0.0, 0.0) } else { (a.0 / m, a.1 / m) }
        }
        other => return Err(format!("`complex.{other}` is not computed")),
    })
}

fn float_of(frame: &VmFrame<'_>, ty: TypeId) -> Result<FloatKind, String> {
    match frame.ctx.get_type(ty.base()) {
        Some(Type::Complex(inner)) => match frame.ctx.get_type(inner.base()) {
            Some(Type::Float(k)) => Ok(*k),
            _ => Err("a complex number of something that is not a float".into()),
        },
        Some(Type::Float(k)) => Ok(*k),
        _ => Err("not a complex number".into()),
    }
}

fn to_f64(v: &Value) -> Result<f64, String> {
    match v {
        Value::Float(f) => Ok(*f),
        Value::BigFloat(bf) => Ok(bf.to_f64()),
        _ => v.float(),
    }
}

fn scalar_val(kind: FloatKind, x: f64) -> Result<Value, String> {
    if num::is_big(kind) {
        num::float_from_f64(kind, x)
    } else {
        Ok(Value::Float(num::round(kind, x)))
    }
}

fn parts(v: &Value) -> Result<C, String> {
    match v {
        Value::Struct(items) if items.len() == 2 => Ok((to_f64(&items[0])?, to_f64(&items[1])?)),
        _ => Err("a complex number that is not two floats".into()),
    }
}

fn make(kind: FloatKind, c: C) -> Result<Value, String> {
    Ok(Value::Struct(Arc::new(vec![
        scalar_val(kind, c.0)?,
        scalar_val(kind, c.1)?,
    ])))
}

fn exec(frame: &mut VmFrame<'_>, op: OpId) -> Result<Option<Flow>, String> {
    let name = frame.op_name();
    let Some(kind) = kind_of(name) else {
        return Ok(None);
    };
    let result_ty = frame.result_type(op, 0)?;
    let value = match kind {
        "constant" => {
            let ty = result_ty;
            let k = float_of(frame, ty)?;
            let Some(crate::parser::ir::attr::AttrValue::List(items, _)) = frame.attr(op, "value").cloned() else {
                return Err("a complex constant that is not `[re, im]`".into());
            };
            if items.len() != 2 {
                return Err("a complex constant that is not `[re, im]`".into());
            }
            let re = number_val(frame, k, &items[0])?;
            let im = number_val(frame, k, &items[1])?;
            Value::Struct(Arc::new(vec![re, im]))
        }
        "create" => {
            let k = float_of(frame, result_ty)?;
            let re = frame.operand(op, 0)?;
            let im = frame.operand(op, 1)?;
            if num::is_big(k) {
                Value::Struct(Arc::new(vec![re, im]))
            } else {
                make(k, (to_f64(&re)?, to_f64(&im)?))?
            }
        }
        "powi" => {
            let k = float_of(frame, result_ty)?;
            let base = parts(&frame.operand(op, 0)?)?;
            let n = frame.operand(op, 1)?.int()?;
            let mut r = (1.0, 0.0);
            for _ in 0..n.unsigned_abs() {
                r = mul(r, base);
            }
            if n < 0 {
                r = div((1.0, 0.0), r);
            }
            make(k, r)?
        }
        _ if name == "complex.re" => match frame.operand(op, 0)? {
            Value::Struct(items) if items.len() == 2 => items[0].clone(),
            _ => return Err("a complex number that is not two floats".into()),
        },
        _ if name == "complex.im" => match frame.operand(op, 0)? {
            Value::Struct(items) if items.len() == 2 => items[1].clone(),
            _ => return Err("a complex number that is not two floats".into()),
        },
        _ => {
            let operand_ty = frame.operand_type(op, 0)?;
            let k = float_of(frame, operand_ty)?;
            let args = frame
                .operands(op)?
                .iter()
                .map(parts)
                .collect::<Result<Vec<_>, _>>()?;
            match name {
                "complex.abs" => scalar_val(k, args[0].0.hypot(args[0].1))?,
                "complex.angle" => scalar_val(k, args[0].1.atan2(args[0].0))?,
                "complex.eq" => Value::Int((args[0] == args[1]) as i64),
                "complex.neq" => Value::Int((args[0] != args[1]) as i64),
                _ => make(k, apply(name.trim_start_matches("complex."), &args)?)?,
            }
        }
    };
    frame.set(op, 0, value)?;
    Ok(Some(Flow::Next))
}

fn number_val(frame: &VmFrame<'_>, kind: FloatKind, item: &crate::parser::ir::attr::AttrValue) -> Result<Value, String> {
    use crate::parser::ir::attr::AttrValue as A;
    match item {
        A::Typed { value, .. } => match frame.ctx.get_attr(*value) {
            Some(inner) => number_val(frame, kind, inner),
            None => Err("a number that is not there".into()),
        },
        A::Real(id, _) => {
            let r = frame.module.real(*id).ok_or("a number that is not there")?;
            num::literal(kind, &r.mantissa, &r.exponent, r.is_decimal)
        }
        A::Int(id, _) => {
            let n = frame.module.integer(*id).ok_or("a number that is not there")?;
            num::literal(kind, n, &rug::Integer::from(0), true)
        }
        _ => Err("a complex constant part that is not a number".into()),
    }
}

#[cfg(test)]
mod tests;
