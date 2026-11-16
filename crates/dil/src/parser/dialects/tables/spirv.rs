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
    /// The operand: a cast between the storage classes of a pointer changes where the memory is, and a host has one memory.
    Identity,
    /// `min(max(x, lo), hi)`
    Clamp(&'static str, &'static str),
    /// `SMod` (the result takes the sign of the divisor) and `FMod`.
    SMod,
    FMod,
    /// A test of a float: `IsNan`, `IsInf`, `IsFinite`, `IsNormal`.
    FloatTest(&'static str),
    BitReverse,
    /// `BitFieldInsert`, and the two extracts (`true` for the signed one).
    FieldInsert,
    FieldExtract(bool),
    /// The two results of an add with carry or a subtract with borrow, as a struct `(low, high)`.
    CarryBorrow(bool),
    /// `SMulExtended` (`true`) and `UMulExtended`: the low and high halves of the product.
    MulExtended(bool),
    Undef,
    /// A shift: the specification leaves a shift by the width or more undefined, and the VM stops on it, so here it is the result the shift has in the limit (zero, or
    /// the sign for a right shift of the arithmetic kind). `true` for that kind.
    Shift(&'static str, bool),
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
    ("spirv.ShiftLeftLogical", How::Shift("arith.shli", false)),
    ("spirv.ShiftRightLogical", How::Shift("arith.shrui", false)),
    ("spirv.ShiftRightArithmetic", How::Shift("arith.shrsi", true)),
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
    ("spirv.SMod", How::SMod),
    ("spirv.FMod", How::FMod),
    ("spirv.IsNan", How::FloatTest("nan")),
    ("spirv.IsInf", How::FloatTest("inf")),
    ("spirv.IsFinite", How::FloatTest("finite")),
    ("spirv.IsNormal", How::FloatTest("normal")),
    ("spirv.Ordered", How::FloatCompare("ord")),
    ("spirv.Unordered", How::FloatCompare("uno")),
    ("spirv.BitCount", How::Same("math.ctpop")),
    ("spirv.BitReverse", How::BitReverse),
    ("spirv.BitFieldInsert", How::FieldInsert),
    ("spirv.BitFieldSExtract", How::FieldExtract(true)),
    ("spirv.BitFieldUExtract", How::FieldExtract(false)),
    ("spirv.IAddCarry", How::CarryBorrow(true)),
    ("spirv.ISubBorrow", How::CarryBorrow(false)),
    ("spirv.SMulExtended", How::MulExtended(true)),
    ("spirv.UMulExtended", How::MulExtended(false)),
    ("spirv.Undef", How::Undef),
    ("spirv.Select", How::Select),
    ("spirv.Constant", How::Constant),
    ("spirv.PtrCastToGeneric", How::Identity),
    ("spirv.GenericCastToPtr", How::Identity),
    ("spirv.GenericCastToPtrExplicit", How::Identity),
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
    L.get_or_init(|| {
        let names: Vec<&'static str> = OPS.iter().map(|(n, _)| *n).chain(super::spirv_composite::names()).chain(super::spirv_flow::NAMES.iter().copied()).collect();
        Box::leak(names.into_boxed_slice())
    })
}

pub(super) fn hooks() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("arith", all_patterns)), exec: None, lowered: &[], types: Some((&["spirv.ptr", "spirv.array", "spirv.struct", "spirv.matrix"], builtin)) }
}

/// What the types are here: a pointer is an address (the type it leads to is written on the ops that use it), a struct is its fields in order, an array is its elements, and
/// a matrix is the array of its columns.
fn builtin(name: &str, params: &[TypeId], text: &str) -> Option<crate::parser::ir::dialect::dialect::Builtin> {
    use crate::parser::ir::dialect::dialect::Builtin;
    match name {
        "spirv.ptr" => Some(Builtin::New(Type::Ptr)),
        "spirv.struct" => Some(Builtin::Tuple(params.to_vec())),
        // `<4 x i32, stride = 4>`
        "spirv.array" | "spirv.matrix" => {
            let len = text.strip_prefix('<')?.split('x').next()?.trim().parse::<u64>().ok()?;
            Some(Builtin::Array(*params.first()?, len))
        }
        _ => None,
    }
}

/// `!spirv.array<4 x i32, stride = 4>`, `!spirv.matrix<3 x vector<2xf32>>`, `!spirv.struct<(f32, i32)>` (or `<f32, i32>`, with `[offset]` decorations that are not kept) and
/// `!spirv.ptr<i32, Function>`: the types inside are the body of the type.
pub(super) fn parse_type(p: &mut Parser, name: &str, ctx: crate::parser::ir::dialect::dialect::ParseContext) -> CstParserResult {
    use crate::lexer::tokens::IrTokenKind::*;
    if ctx != crate::parser::ir::dialect::dialect::ParseContext::TypeInner || !p.at(LAngle) {
        return CstParserResult::Skip;
    }
    // what is left of the body after the types: `, stride = 4`, a storage class
    let skip_to_end = |p: &mut Parser| {
        while !p.at(RAngle) && !p.at_eof() {
            p.bump_any();
        }
    };
    match name {
        "spirv.array" | "spirv.matrix" => {
            let m = p.start();
            p.bump_any();
            if p.at(IntLiteral) {
                p.bump_any();
            }
            p.expect_kw("x");
            p.ty();
            skip_to_end(p);
            p.expect(RAngle);
            m.complete(p, NodeKind::AttrDialect);
        }
        "spirv.struct" => {
            let m = p.start();
            p.bump_any();
            let parenthesized = p.eat(LParen);
            let end = if parenthesized { RParen } else { RAngle };
            while !p.at(end) && !p.at_eof() {
                p.ty();
                // `[0]`, `[0 NonWritable]`: where the member is, not what it is
                if p.eat(LBracket) {
                    while !p.at(RBracket) && !p.at_eof() {
                        p.bump_any();
                    }
                    p.expect(RBracket);
                }
                if !p.eat(Comma) {
                    break;
                }
            }
            if parenthesized {
                p.expect(RParen);
            }
            p.expect(RAngle);
            m.complete(p, NodeKind::AttrDialect);
        }
        "spirv.ptr" => {
            let m = p.start();
            p.bump_any();
            p.ty();
            skip_to_end(p);
            p.expect(RAngle);
            m.complete(p, NodeKind::AttrDialect);
        }
        _ => return CstParserResult::Skip,
    }
    CstParserResult::Success
}

fn all_patterns(set: &mut PatternSet) {
    patterns(set);
    super::spirv_composite::patterns(set);
    super::spirv_flow::patterns(set);
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    if let CstParserResult::Success = super::spirv_composite::parse(p, name) {
        return CstParserResult::Success;
    }
    if let CstParserResult::Success = super::spirv_flow::parse(p, name) {
        return CstParserResult::Success;
    }
    let Some(how) = table().get(name) else { return CstParserResult::Skip };
    if matches!(how, How::Constant) {
        p.opt_attr_dict();
        p.attr_value();
        // a list of the parts of an array or a struct has its type after it: `[1 : i32, 2 : i32] : !spirv.array<2 x i32>`
        if p.at(Colon) {
            p.colon_type();
        }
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
    if let ConvertResult::Success = super::spirv_composite::convert(cx, name) {
        return ConvertResult::Success;
    }
    if let ConvertResult::Success = super::spirv_flow::convert(cx, name) {
        return ConvertResult::Success;
    }
    let Some(&how) = table().get(name) else { return ConvertResult::Skip };
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.add_flags(OpFlags::PURE);
    if matches!(how, How::Constant) {
        let Some(node) = cx.find(NodeKind::AttrValue) else { return ConvertResult::Success };
        let mut value = cx.attr(node);
        let mut ty = match cx.ctx().get_attr(value) {
            Some(AttrValue::Typed { ty, .. }) => Some(*ty),
            Some(AttrValue::Dense { ty, .. }) => Some(*ty),
            Some(AttrValue::Bool(..)) => Some(cx.intern_type(Type::Integer(1))),
            _ => None,
        };
        // the parts of an array or a struct: the type written after the list is the type of the constant
        if ty.is_none() && matches!(cx.ctx().get_attr(value), Some(AttrValue::List(..))) {
            if let Some(t) = cx.colon_type() {
                value = cx.intern_attr(AttrValue::Typed { value, ty: t, span: crate::parser::ir::loc::TokenSpanIndex::INVALID });
                ty = Some(t);
            }
        }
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
                // `: vector<3xi32>, i8, i8`: the base (and the inserted bits), then the offset and the count
                How::FieldInsert => Some(match i {
                    0 | 1 => first,
                    n => inputs.get(n - 1).copied().unwrap_or(first),
                }),
                How::FieldExtract(_) => Some(inputs.get(i).copied().unwrap_or(first)),
                // `: !spirv.struct<(i32, i32)>`: the operands are the first field
                How::CarryBorrow(_) | How::MulExtended(_) => Some(pair_part(cx, first)),
                _ => Some(first),
            };
            cx.operand(u, want);
        }
    }
    let result = match how {
        How::IntCompare(_) | How::FloatCompare(_) | How::FloatTest(_) => shaped_bool(cx, first, i1),
        How::Cast(_) | How::IntConvert(_) | How::FloatConvert | How::Identity => to.unwrap_or(first),
        How::Select => inputs.get(1).copied().unwrap_or(first),
        _ => first,
    };
    cx.results(&[result]);
    ConvertResult::Success
}

/// The type of the parts of the pair `(T, T)` that `IAddCarry` and the like give.
fn pair_part(cx: &mut OpConv, pair: TypeId) -> TypeId {
    match cx.type_of(pair) {
        Some(Type::Aggregate { fields, .. }) if !fields.is_empty() => fields[0].ty,
        _ => pair,
    }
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
            // an array, a struct or a matrix is made of its parts
            if matches!(rw.ctx().get_type(ty.base())?, Type::Array { .. } | Type::Aggregate { .. }) {
                let made = composite_constant(rw, op, attr, ty)?;
                return rw.replace(op, &[made]);
            }
            rw.replace_with(op, OpSpec::new("arith.constant").result(ty).attr("value", attr))
        }
        How::Identity => {
            let [x] = <[ValueId; 1]>::try_from(operands).ok()?;
            rw.replace(op, &[x])
        }
        How::SMod | How::FMod => {
            let [a, b] = <[ValueId; 2]>::try_from(operands).ok()?;
            let float = matches!(how, How::FMod);
            let rem = made(rw, op, OpSpec::new(if float { "arith.remf" } else { "arith.remsi" }).operands(&[a, b]).result(ty));
            let zero = if float { float_k(rw, op, 0, 0, ty)? } else { int_k(rw, op, 0, ty)? };
            let bool_ty = bool_of(rw, ty)?;
            let (ne, lt) = if float { (("arith.cmpf", "une"), ("arith.cmpf", "olt")) } else { (("arith.cmpi", "ne"), ("arith.cmpi", "slt")) };
            let nonzero = compare(rw, op, ne, rem, zero, bool_ty);
            let rem_neg = compare(rw, op, lt, rem, zero, bool_ty);
            let div_neg = compare(rw, op, lt, b, zero, bool_ty);
            let signs = compare(rw, op, ("arith.cmpi", "ne"), rem_neg, div_neg, bool_ty);
            let fix = made(rw, op, OpSpec::new("arith.andi").operands(&[nonzero, signs]).result(bool_ty));
            let shifted = made(rw, op, OpSpec::new(if float { "arith.addf" } else { "arith.addi" }).operands(&[rem, b]).result(ty));
            rw.replace_with(op, OpSpec::new("arith.select").operands(&[fix, shifted, rem]).result(ty))
        }
        How::FloatTest(kind) => {
            let [x] = <[ValueId; 1]>::try_from(operands).ok()?;
            let xty = rw.module().value(x).ty;
            let zero = float_k(rw, op, 0, 0, xty)?;
            let diff = made(rw, op, OpSpec::new("arith.subf").operands(&[x, x]).result(xty));
            let finite = compare(rw, op, ("arith.cmpf", "oeq"), diff, zero, ty);
            match kind {
                "nan" => {
                    let p = predicate(rw, "uno");
                    rw.replace_with(op, OpSpec::new("arith.cmpf").operands(&[x, x]).result(ty).attr("predicate", p))
                }
                "finite" => rw.replace(op, &[finite]),
                "inf" => {
                    let ordered = compare(rw, op, ("arith.cmpf", "ord"), x, x, ty);
                    let unequal = compare(rw, op, ("arith.cmpf", "une"), diff, zero, ty);
                    rw.replace_with(op, OpSpec::new("arith.andi").operands(&[ordered, unequal]).result(ty))
                }
                _ => {
                    // finite, and not smaller than the smallest normal number
                    let (mantissa, exponent) = match width(rw, xty)? {
                        16 => (6_103_515_625, -14),
                        32 => (117_549_435, -46),
                        64 => (22_250_738_585_072_014, -324),
                        _ => return None,
                    };
                    let least = float_k(rw, op, mantissa, exponent, xty)?;
                    let abs = made(rw, op, OpSpec::new("math.absf").operand(x).result(xty));
                    let big = compare(rw, op, ("arith.cmpf", "oge"), abs, least, ty);
                    rw.replace_with(op, OpSpec::new("arith.andi").operands(&[finite, big]).result(ty))
                }
            }
        }
        How::BitReverse => {
            let [x] = <[ValueId; 1]>::try_from(operands).ok()?;
            let w = width(rw, ty)?;
            if !w.is_power_of_two() || w < 2 {
                return None;
            }
            let mut x = x;
            let mut k = 1u32;
            while k < w {
                // swap the groups of `k` bits that are next to each other
                let mut mask: i128 = 0;
                for i in 0..w {
                    if (i / k) % 2 == 0 {
                        mask |= 1 << i;
                    }
                }
                if mask >= 1 << (w - 1) {
                    mask -= 1 << w;
                }
                let (m, by) = (int_k(rw, op, mask, ty)?, int_k(rw, op, i128::from(k), ty)?);
                let low = made(rw, op, OpSpec::new("arith.andi").operands(&[x, m]).result(ty));
                let low = made(rw, op, OpSpec::new("arith.shli").operands(&[low, by]).result(ty));
                let high = made(rw, op, OpSpec::new("arith.shrui").operands(&[x, by]).result(ty));
                let high = made(rw, op, OpSpec::new("arith.andi").operands(&[high, m]).result(ty));
                x = made(rw, op, OpSpec::new("arith.ori").operands(&[low, high]).result(ty));
                k *= 2;
            }
            rw.replace(op, &[x])
        }
        How::FieldInsert => {
            let [base, insert, offset, count] = <[ValueId; 4]>::try_from(operands).ok()?;
            let w = width(rw, ty)?;
            let (offset, count) = (as_type(rw, op, offset, ty)?, as_type(rw, op, count, ty)?);
            let (zero, ones, wide) = (int_k(rw, op, 0, ty)?, int_k(rw, op, -1, ty)?, int_k(rw, op, i128::from(w), ty)?);
            let bool_ty = bool_of(rw, ty)?;
            let none = compare(rw, op, ("arith.cmpi", "eq"), count, zero, bool_ty);
            let by = made(rw, op, OpSpec::new("arith.subi").operands(&[wide, count]).result(ty));
            let by = made(rw, op, OpSpec::new("arith.select").operands(&[none, zero, by]).result(ty));
            let run = made(rw, op, OpSpec::new("arith.shrui").operands(&[ones, by]).result(ty));
            let run = made(rw, op, OpSpec::new("arith.select").operands(&[none, zero, run]).result(ty));
            let mask = made(rw, op, OpSpec::new("arith.shli").operands(&[run, offset]).result(ty));
            let keep = made(rw, op, OpSpec::new("arith.xori").operands(&[mask, ones]).result(ty));
            let kept = made(rw, op, OpSpec::new("arith.andi").operands(&[base, keep]).result(ty));
            let put = made(rw, op, OpSpec::new("arith.shli").operands(&[insert, offset]).result(ty));
            let put = made(rw, op, OpSpec::new("arith.andi").operands(&[put, mask]).result(ty));
            rw.replace_with(op, OpSpec::new("arith.ori").operands(&[kept, put]).result(ty))
        }
        How::FieldExtract(signed) => {
            let [base, offset, count] = <[ValueId; 3]>::try_from(operands).ok()?;
            let w = width(rw, ty)?;
            let (offset, count) = (as_type(rw, op, offset, ty)?, as_type(rw, op, count, ty)?);
            let (zero, wide) = (int_k(rw, op, 0, ty)?, int_k(rw, op, i128::from(w), ty)?);
            let bool_ty = bool_of(rw, ty)?;
            let none = compare(rw, op, ("arith.cmpi", "eq"), count, zero, bool_ty);
            // the field is moved to the top of the word, then down again
            let right = made(rw, op, OpSpec::new("arith.subi").operands(&[wide, count]).result(ty));
            let left = made(rw, op, OpSpec::new("arith.subi").operands(&[right, offset]).result(ty));
            let left = made(rw, op, OpSpec::new("arith.select").operands(&[none, zero, left]).result(ty));
            let right = made(rw, op, OpSpec::new("arith.select").operands(&[none, zero, right]).result(ty));
            let up = made(rw, op, OpSpec::new("arith.shli").operands(&[base, left]).result(ty));
            let down = made(rw, op, OpSpec::new(if signed { "arith.shrsi" } else { "arith.shrui" }).operands(&[up, right]).result(ty));
            rw.replace_with(op, OpSpec::new("arith.select").operands(&[none, zero, down]).result(ty))
        }
        How::CarryBorrow(add) => {
            let [a, b] = <[ValueId; 2]>::try_from(operands).ok()?;
            let part = rw.module().value(a).ty;
            let low = made(rw, op, OpSpec::new(if add { "arith.addi" } else { "arith.subi" }).operands(&[a, b]).result(part));
            let bool_ty = bool_of(rw, part)?;
            let wrapped = if add { compare(rw, op, ("arith.cmpi", "ult"), low, a, bool_ty) } else { compare(rw, op, ("arith.cmpi", "ult"), a, b, bool_ty) };
            let high = made(rw, op, OpSpec::new("arith.extui").operand(wrapped).result(part));
            rw.replace_with(op, OpSpec::new("struct.make").operands(&[low, high]).result(ty))
        }
        How::MulExtended(signed) => {
            let [a, b] = <[ValueId; 2]>::try_from(operands).ok()?;
            let part = rw.module().value(a).ty;
            let product = rw.create_before(op, OpSpec::new(if signed { "arith.mulsi_extended" } else { "arith.mului_extended" }).operands(&[a, b]).result(part).result(part));
            let halves = rw.results(product);
            rw.replace_with(op, OpSpec::new("struct.make").operands(&[halves[0], halves[1]]).result(ty))
        }
        How::Shift(name, arithmetic) => {
            let [x, by] = <[ValueId; 2]>::try_from(operands).ok()?;
            let w = width(rw, ty)?;
            // the amount has the type of the operand in the IR (SPIR-V lets it have another width)
            let by = as_type(rw, op, by, ty)?;
            let wide = int_k(rw, op, i128::from(w), ty)?;
            let bool_ty = bool_of(rw, ty)?;
            let over = compare(rw, op, ("arith.cmpi", "uge"), by, wide, bool_ty);
            let limit = int_k(rw, op, if arithmetic { i128::from(w) - 1 } else { 0 }, ty)?;
            let by = made(rw, op, OpSpec::new("arith.select").operands(&[over, limit, by]).result(ty));
            let shifted = made(rw, op, OpSpec::new(name).operands(&[x, by]).result(ty));
            if arithmetic {
                rw.replace(op, &[shifted])
            } else {
                let zero = int_k(rw, op, 0, ty)?;
                rw.replace_with(op, OpSpec::new("arith.select").operands(&[over, zero, shifted]).result(ty))
            }
        }
        How::Undef => rw.replace_with(op, OpSpec::new("ub.poison").result(ty)),
        How::Clamp(min, max) => {
            let [x, lo, hi] = <[ValueId; 3]>::try_from(operands).ok()?;
            let upper = rw.create_before(op, OpSpec::new(min).operands(&[x, hi]).result(ty));
            let upper = rw.results(upper)[0];
            rw.replace_with(op, OpSpec::new(max).operands(&[upper, lo]).result(ty))
        }
    }
}

/// The value of a constant of type `ty` written as `attr`: a list of the parts of an array or a struct (`[1 : i32, 2.0 : f32]`), each a constant of its own, or one value of a scalar or a vector.
pub(super) fn composite_constant(rw: &mut Rw, op: crate::parser::ir::ids::OpId, attr: crate::parser::ir::ids::AttrId, ty: TypeId) -> Option<ValueId> {
    let written = rw.ctx().get_attr(attr)?.clone();
    let inner = match &written {
        AttrValue::Typed { value, .. } if matches!(rw.ctx().get_attr(*value), Some(AttrValue::List(..))) => rw.ctx().get_attr(*value)?.clone(),
        other => other.clone(),
    };
    let parts: Vec<TypeId> = match rw.ctx().get_type(ty.base())?.clone() {
        Type::Array { elem, len } => {
            let n = match inner {
                AttrValue::List(ref items, _) => items.len(),
                _ => return None,
            };
            let _ = len;
            vec![elem; n]
        }
        Type::Aggregate { fields, .. } => fields.iter().map(|f| f.ty).collect(),
        _ => {
            // a leaf: a literal gets the type it stands for
            let literal = match written {
                AttrValue::Int(..) | AttrValue::Real(..) | AttrValue::Bool(..) => {
                    let inner = rw.ctx().intern_attr(written);
                    rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID })
                }
                _ => attr,
            };
            return Some(rw.constant(op, literal, ty));
        }
    };
    let AttrValue::List(items, _) = inner else { return None };
    if items.len() != parts.len() {
        return None;
    }
    let mut values = Vec::new();
    for (item, part) in items.into_iter().zip(parts) {
        let id = rw.ctx().intern_attr(item);
        values.push(composite_constant(rw, op, id, part)?);
    }
    let name = if matches!(rw.ctx().get_type(ty.base())?, Type::Array { .. }) { "array.make" } else { "struct.make" };
    Some(made(rw, op, OpSpec::new(name).operands(&values).result(ty)))
}

fn made(rw: &mut Rw, op: crate::parser::ir::ids::OpId, spec: OpSpec) -> ValueId {
    let o = rw.create_before(op, spec);
    rw.results(o)[0]
}

fn predicate(rw: &Rw, word: &str) -> crate::parser::ir::ids::AttrId {
    let text = rw.module().intern_string(word);
    rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID))
}

fn compare(rw: &mut Rw, op: crate::parser::ir::ids::OpId, (name, word): (&'static str, &str), a: ValueId, b: ValueId, ty: TypeId) -> ValueId {
    let p = predicate(rw, word);
    made(rw, op, OpSpec::new(name).operands(&[a, b]).result(ty).attr("predicate", p))
}

/// `i1`, or the vector of `i1`, in the shape of `ty`.
fn bool_of(rw: &mut Rw, ty: TypeId) -> Option<TypeId> {
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    Some(match rw.ctx().get_type(ty.base())?.clone() {
        Type::Vector { dims, .. } => rw.ctx().intern_type(Type::Vector { elem: i1, dims }),
        _ => i1,
    })
}

/// The integer `n` of type `ty` (a scalar, or a vector of it).
fn int_k(rw: &mut Rw, op: crate::parser::ir::ids::OpId, n: i128, ty: TypeId) -> Option<ValueId> {
    let id = rw.module().intern_int(n);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
    splat_if_shaped(rw, op, typed, ty)
}

/// The decimal `mantissa * 10^exponent` of the float type `ty` (or a vector of it).
fn float_k(rw: &mut Rw, op: crate::parser::ir::ids::OpId, mantissa: i128, exponent: i64, ty: TypeId) -> Option<ValueId> {
    let real = dark_lang_common::value_store::Real::new(rug::Integer::from(mantissa), rug::Integer::from(exponent), true);
    let id = rw.module().buf.value_store.intern_real(real);
    let inner = rw.ctx().intern_attr(AttrValue::Real(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
    splat_if_shaped(rw, op, typed, ty)
}

/// `v`, an integer of any width, as an integer of the type of `like` (a scalar, or the vector of it).
fn as_type(rw: &mut Rw, op: crate::parser::ir::ids::OpId, v: ValueId, like: TypeId) -> Option<ValueId> {
    let have = rw.module().value(v).ty;
    if have == like {
        return Some(v);
    }
    let scalar_like = match rw.ctx().get_type(like.base())?.clone() {
        Type::Vector { elem, .. } => elem,
        _ => like,
    };
    let (from, to) = (width(rw, have)?, width(rw, scalar_like)?);
    let mut v = v;
    if from != to {
        v = made(rw, op, OpSpec::new(if to < from { "arith.trunci" } else { "arith.extui" }).operand(v).result(scalar_like));
    }
    if scalar_like != like {
        v = made(rw, op, OpSpec::new("vector.splat").operand(v).result(like));
    }
    Some(v)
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
