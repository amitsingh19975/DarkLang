//! The expression ops of `spirv` (arithmetic, bitwise, comparison, conversion, `Select`, `Constant`, and the `GL` and `CL` math functions) as `arith` and `math`, so a SPIR-V
//! computation runs in the VM and lowers to MLIR. They are written as SPIR-V's own syntax writes them, `spirv.IAdd %a, %b : i32`, and work where any op does (in a
//! `func.func`). Not here: the module and function structure (`spirv.module`, `spirv.func`, entry points), memory (`Variable`, `Load`, `Store`, access chains), structured control flow
//! (`mlir.selection`, `mlir.loop`), images, groups and subgroups, cooperative matrices, atomics, the `ARM`, `INTEL`, `EXT`, `KHR` and `Tosa` extensions.
//!
//! ```text
//! %s = spirv.FAdd %a, %b : f32          %c = spirv.SLessThan %i, %j : i32          %f = spirv.ConvertSToF %i : i32 to f32
//! %r = spirv.Select %c, %a, %b : i1, f32          %k = spirv.Constant 42 : i32          %q = spirv.GL.Sqrt %x : f32
//! ```

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::parser::{
    convert::dialect::{ConvertResult, OpConv},
    cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
    ir::{
        attr::AttrValue,
        flags::OpFlags,
        ids::{TypeId, ValueId},
        loc::TokenSpanIndex,
        types::Type,
    },
    rewrite::{OpSpec, PatternSet, Rewriter},
};

use super::Hooks;
use crate::lexer::tokens::IrTokenKind::Colon;

/// How a SPIR-V op is computed.
#[derive(Clone, Copy)]
enum How {
    /// One op for any type.
    Same(&'static str),
    /// `0 - x`
    Negate,
    /// `x xor all ones`
    Not,
    /// A comparison with this predicate (`cmpi` for integers and booleans, `cmpf` for floats).
    IntCompare(&'static str),
    FloatCompare(&'static str),
    /// Integer widths: the sign-extending, zero-extending or truncating conversion.
    IntConvert(bool),
    FloatConvert,
    /// `to` is named.
    Cast(&'static str),
    Select,
    Constant,
    /// `min(max(x, lo), hi)`
    Clamp(&'static str, &'static str),
}

const OPS: &[(&str, How)] = &[
    ("spirv.IAdd", How::Same("arith.addi")),
    ("spirv.ISub", How::Same("arith.subi")),
    ("spirv.IMul", How::Same("arith.muli")),
    ("spirv.SDiv", How::Same("arith.divsi")),
    ("spirv.UDiv", How::Same("arith.divui")),
    ("spirv.SRem", How::Same("arith.remsi")),
    ("spirv.UMod", How::Same("arith.remui")),
    ("spirv.FAdd", How::Same("arith.addf")),
    ("spirv.FSub", How::Same("arith.subf")),
    ("spirv.FMul", How::Same("arith.mulf")),
    ("spirv.FDiv", How::Same("arith.divf")),
    ("spirv.FRem", How::Same("arith.remf")),
    ("spirv.BitwiseAnd", How::Same("arith.andi")),
    ("spirv.BitwiseOr", How::Same("arith.ori")),
    ("spirv.BitwiseXor", How::Same("arith.xori")),
    ("spirv.ShiftLeftLogical", How::Same("arith.shli")),
    ("spirv.ShiftRightLogical", How::Same("arith.shrui")),
    ("spirv.ShiftRightArithmetic", How::Same("arith.shrsi")),
    ("spirv.LogicalAnd", How::Same("arith.andi")),
    ("spirv.LogicalOr", How::Same("arith.ori")),
    ("spirv.LogicalEqual", How::IntCompare("eq")),
    ("spirv.LogicalNotEqual", How::IntCompare("ne")),
    ("spirv.FNegate", How::Same("arith.negf")),
    ("spirv.SNegate", How::Negate),
    ("spirv.Not", How::Not),
    ("spirv.LogicalNot", How::Not),
    ("spirv.IEqual", How::IntCompare("eq")),
    ("spirv.INotEqual", How::IntCompare("ne")),
    ("spirv.SGreaterThan", How::IntCompare("sgt")),
    ("spirv.SGreaterThanEqual", How::IntCompare("sge")),
    ("spirv.SLessThan", How::IntCompare("slt")),
    ("spirv.SLessThanEqual", How::IntCompare("sle")),
    ("spirv.UGreaterThan", How::IntCompare("ugt")),
    ("spirv.UGreaterThanEqual", How::IntCompare("uge")),
    ("spirv.ULessThan", How::IntCompare("ult")),
    ("spirv.ULessThanEqual", How::IntCompare("ule")),
    ("spirv.FOrdEqual", How::FloatCompare("oeq")),
    ("spirv.FOrdNotEqual", How::FloatCompare("one")),
    ("spirv.FOrdGreaterThan", How::FloatCompare("ogt")),
    ("spirv.FOrdGreaterThanEqual", How::FloatCompare("oge")),
    ("spirv.FOrdLessThan", How::FloatCompare("olt")),
    ("spirv.FOrdLessThanEqual", How::FloatCompare("ole")),
    ("spirv.FUnordEqual", How::FloatCompare("ueq")),
    ("spirv.FUnordNotEqual", How::FloatCompare("une")),
    ("spirv.FUnordGreaterThan", How::FloatCompare("ugt")),
    ("spirv.FUnordGreaterThanEqual", How::FloatCompare("uge")),
    ("spirv.FUnordLessThan", How::FloatCompare("ult")),
    ("spirv.FUnordLessThanEqual", How::FloatCompare("ule")),
    ("spirv.SConvert", How::IntConvert(true)),
    ("spirv.UConvert", How::IntConvert(false)),
    ("spirv.FConvert", How::FloatConvert),
    ("spirv.ConvertSToF", How::Cast("arith.sitofp")),
    ("spirv.ConvertUToF", How::Cast("arith.uitofp")),
    ("spirv.ConvertFToS", How::Cast("arith.fptosi")),
    ("spirv.ConvertFToU", How::Cast("arith.fptoui")),
    ("spirv.Bitcast", How::Cast("arith.bitcast")),
    ("spirv.Select", How::Select),
    ("spirv.Constant", How::Constant),
    ("spirv.GL.Sqrt", How::Same("math.sqrt")),
    ("spirv.GL.InverseSqrt", How::Same("math.rsqrt")),
    ("spirv.GL.Exp", How::Same("math.exp")),
    ("spirv.GL.Exp2", How::Same("math.exp2")),
    ("spirv.GL.Log", How::Same("math.log")),
    ("spirv.GL.Log2", How::Same("math.log2")),
    ("spirv.GL.Sin", How::Same("math.sin")),
    ("spirv.GL.Cos", How::Same("math.cos")),
    ("spirv.GL.Tan", How::Same("math.tan")),
    ("spirv.GL.Sinh", How::Same("math.sinh")),
    ("spirv.GL.Cosh", How::Same("math.cosh")),
    ("spirv.GL.Tanh", How::Same("math.tanh")),
    ("spirv.GL.Asin", How::Same("math.asin")),
    ("spirv.GL.Acos", How::Same("math.acos")),
    ("spirv.GL.Atan", How::Same("math.atan")),
    ("spirv.GL.Asinh", How::Same("math.asinh")),
    ("spirv.GL.Acosh", How::Same("math.acosh")),
    ("spirv.GL.Atanh", How::Same("math.atanh")),
    ("spirv.GL.Atan2", How::Same("math.atan2")),
    ("spirv.GL.Floor", How::Same("math.floor")),
    ("spirv.GL.Ceil", How::Same("math.ceil")),
    ("spirv.GL.Trunc", How::Same("math.trunc")),
    ("spirv.GL.Round", How::Same("math.round")),
    ("spirv.GL.RoundEven", How::Same("math.roundeven")),
    ("spirv.GL.FAbs", How::Same("math.absf")),
    ("spirv.GL.SAbs", How::Same("math.absi")),
    ("spirv.GL.Pow", How::Same("math.powf")),
    ("spirv.GL.Fma", How::Same("math.fma")),
    ("spirv.GL.FMax", How::Same("arith.maxnumf")),
    ("spirv.GL.FMin", How::Same("arith.minnumf")),
    ("spirv.GL.NMax", How::Same("arith.maximumf")),
    ("spirv.GL.NMin", How::Same("arith.minimumf")),
    ("spirv.GL.SMax", How::Same("arith.maxsi")),
    ("spirv.GL.SMin", How::Same("arith.minsi")),
    ("spirv.GL.UMax", How::Same("arith.maxui")),
    ("spirv.GL.UMin", How::Same("arith.minui")),
    ("spirv.GL.FClamp", How::Clamp("arith.minnumf", "arith.maxnumf")),
    ("spirv.GL.NClamp", How::Clamp("arith.minimumf", "arith.maximumf")),
    ("spirv.GL.SClamp", How::Clamp("arith.minsi", "arith.maxsi")),
    ("spirv.GL.UClamp", How::Clamp("arith.minui", "arith.maxui")),
    ("spirv.CL.sqrt", How::Same("math.sqrt")),
    ("spirv.CL.rsqrt", How::Same("math.rsqrt")),
    ("spirv.CL.exp", How::Same("math.exp")),
    ("spirv.CL.exp2", How::Same("math.exp2")),
    ("spirv.CL.expm1", How::Same("math.expm1")),
    ("spirv.CL.log", How::Same("math.log")),
    ("spirv.CL.log2", How::Same("math.log2")),
    ("spirv.CL.log10", How::Same("math.log10")),
    ("spirv.CL.log1p", How::Same("math.log1p")),
    ("spirv.CL.sin", How::Same("math.sin")),
    ("spirv.CL.cos", How::Same("math.cos")),
    ("spirv.CL.tan", How::Same("math.tan")),
    ("spirv.CL.sinh", How::Same("math.sinh")),
    ("spirv.CL.cosh", How::Same("math.cosh")),
    ("spirv.CL.tanh", How::Same("math.tanh")),
    ("spirv.CL.asin", How::Same("math.asin")),
    ("spirv.CL.acos", How::Same("math.acos")),
    ("spirv.CL.atan", How::Same("math.atan")),
    ("spirv.CL.asinh", How::Same("math.asinh")),
    ("spirv.CL.acosh", How::Same("math.acosh")),
    ("spirv.CL.atanh", How::Same("math.atanh")),
    ("spirv.CL.atan2", How::Same("math.atan2")),
    ("spirv.CL.cbrt", How::Same("math.cbrt")),
    ("spirv.CL.erf", How::Same("math.erf")),
    ("spirv.CL.erfc", How::Same("math.erfc")),
    ("spirv.CL.floor", How::Same("math.floor")),
    ("spirv.CL.ceil", How::Same("math.ceil")),
    ("spirv.CL.trunc", How::Same("math.trunc")),
    ("spirv.CL.round", How::Same("math.round")),
    ("spirv.CL.rint", How::Same("math.roundeven")),
    ("spirv.CL.fabs", How::Same("math.absf")),
    ("spirv.CL.s_abs", How::Same("math.absi")),
    ("spirv.CL.pow", How::Same("math.powf")),
    ("spirv.CL.fma", How::Same("math.fma")),
    ("spirv.CL.copysign", How::Same("math.copysign")),
    ("spirv.CL.fmax", How::Same("arith.maxnumf")),
    ("spirv.CL.fmin", How::Same("arith.minnumf")),
    ("spirv.CL.s_max", How::Same("arith.maxsi")),
    ("spirv.CL.s_min", How::Same("arith.minsi")),
    ("spirv.CL.u_max", How::Same("arith.maxui")),
    ("spirv.CL.u_min", How::Same("arith.minui")),
    ("spirv.CL.fclamp", How::Clamp("arith.minnumf", "arith.maxnumf")),
    ("spirv.CL.s_clamp", How::Clamp("arith.minsi", "arith.maxsi")),
    ("spirv.CL.u_clamp", How::Clamp("arith.minui", "arith.maxui")),
];

fn table() -> &'static HashMap<&'static str, How> {
    static T: OnceLock<HashMap<&'static str, How>> = OnceLock::new();
    T.get_or_init(|| OPS.iter().copied().collect())
}

pub(super) fn lowered() -> &'static [&'static str] {
    static L: OnceLock<&'static [&'static str]> = OnceLock::new();
    L.get_or_init(|| Box::leak(OPS.iter().map(|(n, _)| *n).collect::<Vec<_>>().into_boxed_slice()))
}

pub(super) fn hooks() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("arith", patterns)), exec: None, lowered: &[], types: None }
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    let Some(how) = table().get(name) else { return CstParserResult::Skip };
    if matches!(how, How::Constant) {
        p.opt_attr_dict();
        p.attr_value();
        return CstParserResult::Success;
    }
    p.operands();
    p.opt_attr_dict();
    if p.at(Colon) {
        p.colon_types();
    }
    // `: i32 to f32`
    if p.opt_keyword("to") {
        let m = p.start();
        p.ty();
        m.complete(p, NodeKind::Field);
    }
    CstParserResult::Success
}

fn is_type_node(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType)
}

fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    let Some(&how) = table().get(name) else { return ConvertResult::Skip };
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.add_flags(OpFlags::PURE);
    if matches!(how, How::Constant) {
        let Some(node) = cx.find(NodeKind::AttrValue) else { return ConvertResult::Success };
        let value = cx.attr(node);
        let ty = match cx.ctx().get_attr(value) {
            Some(AttrValue::Typed { ty, .. }) => Some(*ty),
            Some(AttrValue::Dense { ty, .. }) => Some(*ty),
            Some(AttrValue::Bool(..)) => Some(cx.intern_type(Type::Integer(1))),
            _ => None,
        };
        let Some(ty) = ty else {
            let at = cx.at();
            cx.unsupported(at, "a `spirv.Constant` without a type");
            return ConvertResult::Success;
        };
        cx.set_attr("value", value);
        cx.results(&[ty]);
        cx.add_flags(OpFlags::IS_CONST);
        return ConvertResult::Success;
    }
    let mut inputs: Vec<TypeId> = Vec::new();
    let mut to: Option<TypeId> = None;
    for n in cx.nodes() {
        match cx.kind(n) {
            NodeKind::ExprList => inputs = cx.types(n),
            NodeKind::Field => {
                let inner: Vec<_> = cx.children(n).into_iter().filter(|&c| is_type_node(cx.kind(c))).collect();
                if let Some(&c) = inner.first() {
                    to = Some(cx.ty(c));
                }
            }
            _ => {}
        }
    }
    if inputs.is_empty() {
        inputs = cx.colon_types();
    }
    let Some(&first) = inputs.first() else { return ConvertResult::Success };
    let i1 = cx.intern_type(Type::Integer(1));
    if let Some(list) = cx.find(NodeKind::OperandList) {
        let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
        for (i, u) in uses.into_iter().enumerate() {
            let want = match how {
                // `spirv.Select %c, %a, %b : i1, f32`: the condition then the values
                How::Select => Some(if i == 0 { first } else { inputs.get(1).copied().unwrap_or(first) }),
                _ => Some(first),
            };
            cx.operand(u, want);
        }
    }
    let result = match how {
        How::IntCompare(_) | How::FloatCompare(_) => shaped_bool(cx, first, i1),
        How::Cast(_) | How::IntConvert(_) | How::FloatConvert => to.unwrap_or(first),
        How::Select => inputs.get(1).copied().unwrap_or(first),
        _ => first,
    };
    cx.results(&[result]);
    ConvertResult::Success
}

/// `i1`, or the vector of `i1` that a comparison of vectors gives.
fn shaped_bool(cx: &mut OpConv, ty: TypeId, i1: TypeId) -> TypeId {
    match cx.type_of(ty) {
        Some(Type::Vector { dims, .. }) => cx.intern_type(Type::Vector { elem: i1, dims }),
        _ => i1,
    }
}

type Rw<'a, 'b> = Rewriter<'a, 'b>;

fn scalar(rw: &Rw, ty: TypeId) -> Option<Type> {
    match rw.ctx().get_type(ty.base())? {
        Type::Vector { elem, .. } | Type::Tensor { elem, .. } => rw.ctx().get_type(elem.base()).cloned(),
        other => Some(other.clone()),
    }
}

fn width(rw: &Rw, ty: TypeId) -> Option<u32> {
    match scalar(rw, ty)? {
        Type::Integer(n) => Some(n),
        Type::Index => Some(64),
        Type::Float(k) => Some(k.width()),
        _ => None,
    }
}

fn patterns(set: &mut PatternSet) {
    for &(name, how) in OPS {
        set.on(name).named("spirv-to-arith").run(move |rw, op| lower(rw, op, how));
    }
}

fn lower(rw: &mut Rw, op: crate::parser::ir::ids::OpId, how: How) -> Option<()> {
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let result = *rw.results(op).first()?;
    let ty = rw.module().value(result).ty;
    let first = operands.first().map(|&v| rw.module().value(v).ty);
    let same = |rw: &mut Rw, name: &'static str| rw.replace_with(op, OpSpec::new(name).operands(&operands).result(ty));
    let predicate = |rw: &mut Rw, word: &str| {
        let text = rw.module().intern_string(word);
        rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID))
    };
    match how {
        How::Same(name) => same(rw, name),
        How::Negate => {
            let [x] = <[ValueId; 1]>::try_from(operands).ok()?;
            let id = rw.module().intern_int(0);
            let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
            let zero = splat_if_shaped(rw, op, typed, ty)?;
            rw.replace_with(op, OpSpec::new("arith.subi").operands(&[zero, x]).result(ty))
        }
        How::Not => {
            let [x] = <[ValueId; 1]>::try_from(operands).ok()?;
            let id = rw.module().intern_int(-1);
            let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
            let ones = splat_if_shaped(rw, op, typed, ty)?;
            rw.replace_with(op, OpSpec::new("arith.xori").operands(&[x, ones]).result(ty))
        }
        How::IntCompare(word) => {
            let p = predicate(rw, word);
            rw.replace_with(op, OpSpec::new("arith.cmpi").operands(&operands).result(ty).attr("predicate", p))
        }
        How::FloatCompare(word) => {
            let p = predicate(rw, word);
            rw.replace_with(op, OpSpec::new("arith.cmpf").operands(&operands).result(ty).attr("predicate", p))
        }
        How::IntConvert(signed) => {
            let (from, to) = (width(rw, first?)?, width(rw, ty)?);
            let name = if to == from {
                let [x] = <[ValueId; 1]>::try_from(operands).ok()?;
                return rw.replace(op, &[x]);
            } else if to < from {
                "arith.trunci"
            } else if signed {
                "arith.extsi"
            } else {
                "arith.extui"
            };
            same(rw, name)
        }
        How::FloatConvert => {
            let (from, to) = (width(rw, first?)?, width(rw, ty)?);
            if from == to {
                let [x] = <[ValueId; 1]>::try_from(operands).ok()?;
                return rw.replace(op, &[x]);
            }
            same(rw, if to < from { "arith.truncf" } else { "arith.extf" })
        }
        How::Cast(name) => same(rw, name),
        How::Select => same(rw, "arith.select"),
        How::Constant => {
            let value = rw.m().attr(op, "value")?.clone();
            let attr = rw.ctx().intern_attr(value);
            rw.replace_with(op, OpSpec::new("arith.constant").result(ty).attr("value", attr))
        }
        How::Clamp(min, max) => {
            let [x, lo, hi] = <[ValueId; 3]>::try_from(operands).ok()?;
            let upper = rw.create_before(op, OpSpec::new(min).operands(&[x, hi]).result(ty));
            let upper = rw.results(upper)[0];
            rw.replace_with(op, OpSpec::new(max).operands(&[upper, lo]).result(ty))
        }
    }
}

/// A constant of a scalar type as it is; of a vector type, the vector of it.
fn splat_if_shaped(rw: &mut Rw, op: crate::parser::ir::ids::OpId, typed: crate::parser::ir::ids::AttrId, ty: TypeId) -> Option<ValueId> {
    match rw.ctx().get_type(ty.base())? {
        Type::Vector { elem, .. } => {
            // the literal is of the element type
            let scalar_ty = *elem;
            let AttrValue::Typed { value, .. } = rw.ctx().get_attr(typed)?.clone() else { return None };
            let one = rw.ctx().intern_attr(AttrValue::Typed { value, ty: scalar_ty, span: TokenSpanIndex::INVALID });
            let c = rw.constant(op, one, scalar_ty);
            let made = rw.create_before(op, OpSpec::new("vector.splat").operand(c).result(ty));
            Some(rw.results(made)[0])
        }
        _ => Some(rw.constant(op, typed, ty)),
    }
}
