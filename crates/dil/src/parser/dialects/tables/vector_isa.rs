//! The vector instructions of `x86` (`avx.rsqrt`, `avx.intr.dot`, `avx.dot.i8`, `avx10.dot.i8`, `avx512.dot`, `avx512.mask.compress`, `avx512.cvt.packed.f32_to_bf16`) and of
//! `arm_neon` (`intr.smull`, `intr.sdot`, `2d.sdot`, `intr.smmla`, `intr.ummla`, `intr.usmmla`, `intr.bfmmla`) as what they compute: each lane written out with `vector.extractelement`,
//! `arith` and `vector.from_elements` (the vectors have a fixed number of lanes), so the VM runs them and MLIR takes them on any host. The AMX tile ops, the masked
//! rounding and scaling ops, `vp2intersect`, `vcix` and the packed-convert ops that read memory layouts are known, not lowered.
//!
//! ```text
//! %r = x86.avx.rsqrt %a : vector<8xf32>
//! %d = arm_neon.intr.sdot %acc, %a, %b : vector<16xi8>, vector<16xi8> to vector<4xi32>
//! ```

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue,
            flags::OpFlags,
            ids::{AttrId, OpId, TypeId, ValueId},
            loc::TokenSpanIndex,
            types::{Type, VecDim},
        },
        rewrite::{OpSpec, PatternSet, Rewriter},
    },
};

use super::Hooks;

const X86: &[&str] = &[
    "x86.avx.rsqrt",
    "x86.avx.intr.dot",
    "x86.avx.dot.i8",
    "x86.avx10.dot.i8",
    "x86.avx512.dot",
    "x86.avx512.mask.compress",
    "x86.avx512.cvt.packed.f32_to_bf16",
];
const ARM: &[&str] = &[
    "arm_neon.intr.smull",
    "arm_neon.intr.sdot",
    "arm_neon.2d.sdot",
    "arm_neon.intr.smmla",
    "arm_neon.intr.ummla",
    "arm_neon.intr.usmmla",
    "arm_neon.intr.bfmmla",
];

pub(super) fn x86() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("vector", patterns)), exec: None, lowered: X86, types: None }
}

pub(super) fn arm_neon() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("vector", patterns)), exec: None, lowered: ARM, types: None }
}

fn ours(name: &str) -> bool {
    X86.contains(&name) || ARM.contains(&name)
}

/// `op %a, %b : types [-> | to type]`
fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    if !ours(name) {
        return CstParserResult::Skip;
    }
    p.operands();
    p.opt_attr_dict();
    if p.at(Colon) {
        p.colon_types();
    }
    if p.eat(Arrow) || p.opt_keyword("to") {
        let m = p.start();
        p.ty();
        m.complete(p, NodeKind::Field);
    }
    CstParserResult::Success
}

fn is_type_node(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType)
}

fn vector_of(cx: &mut OpConv, ty: TypeId, elem: TypeId) -> TypeId {
    match cx.type_of(ty) {
        Some(Type::Vector { dims, .. }) => cx.intern_type(Type::Vector { elem, dims }),
        _ => ty,
    }
}

fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    if !ours(name) {
        return ConvertResult::Skip;
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    let mut written: Vec<TypeId> = Vec::new();
    let mut after: Option<TypeId> = None;
    for n in cx.nodes() {
        match cx.kind(n) {
            NodeKind::ExprList => written = cx.types(n),
            NodeKind::Field => {
                let inner: Vec<_> = cx.children(n).into_iter().filter(|&c| is_type_node(cx.kind(c))).collect();
                if let Some(&c) = inner.first() {
                    after = Some(cx.ty(c));
                }
            }
            _ => {}
        }
    }
    if written.is_empty() {
        written = cx.colon_types();
    }
    let Some(&t0) = written.first() else { return ConvertResult::Success };
    let i1 = cx.intern_type(Type::Integer(1));
    // the types of the operands and of the result, by what each op writes
    let (operands, result): (Vec<TypeId>, TypeId) = match name {
        "x86.avx.rsqrt" => (vec![t0], t0),
        "x86.avx.intr.dot" => (vec![t0, t0], t0),
        "x86.avx512.cvt.packed.f32_to_bf16" => (vec![t0], after.unwrap_or(t0)),
        // `%w, %a, %b : type(a) -> type(w)`
        "x86.avx.dot.i8" | "x86.avx10.dot.i8" => {
            let w = after.unwrap_or(t0);
            (vec![w, t0, t0], w)
        }
        // `%src, %a, %b : type(a) -> type(src)`
        "x86.avx512.dot" => {
            let src = after.unwrap_or(t0);
            (vec![src, t0, t0], src)
        }
        // `%k, %a, %src : type(dst), type(src)`
        "x86.avx512.mask.compress" => {
            let k = vector_of(cx, t0, i1);
            (vec![k, t0, written.get(1).copied().unwrap_or(t0)], t0)
        }
        "arm_neon.intr.smull" => (vec![t0, t0], after.unwrap_or(t0)),
        // `%a, %b, %c : type(b), type(c) to type(res)`
        "arm_neon.intr.sdot" | "arm_neon.2d.sdot" => {
            let res = after.unwrap_or(t0);
            (vec![res, t0, written.get(1).copied().unwrap_or(t0)], res)
        }
        // `%acc, %src1, %src2 : type(src1) to type(res)`
        _ => {
            let res = after.unwrap_or(t0);
            (vec![res, t0, t0], res)
        }
    };
    if let Some(list) = cx.find(NodeKind::OperandList) {
        let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
        // the compress op takes its `src` only when written
        for (i, u) in uses.into_iter().enumerate() {
            cx.operand(u, operands.get(i).copied());
        }
    }
    cx.results(&[result]);
    cx.add_flags(OpFlags::PURE);
    ConvertResult::Success
}

type Rw<'a, 'b> = Rewriter<'a, 'b>;

fn lanes_of(rw: &Rw, ty: TypeId) -> Option<(usize, TypeId)> {
    match rw.ctx().get_type(ty.base())? {
        Type::Vector { elem, dims } => {
            let mut n = 1usize;
            for d in dims {
                match d {
                    VecDim::Fixed(k) => n = n.checked_mul(*k as usize)?,
                    _ => return None,
                }
            }
            Some((n, *elem))
        }
        _ => None,
    }
}

/// The lane `i` of `v`.
fn ex(rw: &mut Rw, op: OpId, v: ValueId, i: usize) -> Option<ValueId> {
    let (_, elem) = lanes_of(rw, rw.module().value(v).ty)?;
    let index = rw.ctx().intern_type(Type::Index);
    let id = rw.module().intern_int(i as i128);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
    let at = rw.constant(op, typed, index);
    let made = rw.create_before(op, OpSpec::new("vector.extractelement").operands(&[v, at]).result(elem));
    Some(rw.results(made)[0])
}

fn make(rw: &mut Rw, op: OpId, name: &'static str, operands: &[ValueId], ty: TypeId) -> ValueId {
    let made = rw.create_before(op, OpSpec::new(name).operands(operands).result(ty));
    rw.results(made)[0]
}

fn int_of(rw: &Rw, ty: TypeId) -> bool {
    matches!(rw.ctx().get_type(ty.base()), Some(Type::Integer(_)))
}

fn widen(rw: &mut Rw, op: OpId, v: ValueId, to: TypeId, signed: bool) -> ValueId {
    let from = rw.module().value(v).ty;
    if from == to {
        return v;
    }
    let ff = matches!(rw.ctx().get_type(from.base()), Some(Type::Float(_)));
    let name = if ff { "arith.extf" } else if signed { "arith.extsi" } else { "arith.extui" };
    make(rw, op, name, &[v], to)
}

fn assemble(rw: &mut Rw, op: OpId, lanes: &[ValueId], ty: TypeId) -> Option<()> {
    rw.replace_with(op, OpSpec::new("vector.from_elements").operands(lanes).result(ty))
}

/// `acc[i] + sum of a[w*i + j] * b[w*i + j]` for `j` in `0..w`, in `wide`.
fn grouped_dot(rw: &mut Rw, op: OpId, acc: ValueId, a: ValueId, b: ValueId, group: usize, signed_a: bool, signed_b: bool) -> Option<()> {
    let result_ty = rw.module().value(*rw.results(op).first()?).ty;
    let (n, wide) = lanes_of(rw, result_ty)?;
    let float = !int_of(rw, wide);
    let (mul, add) = if float { ("arith.mulf", "arith.addf") } else { ("arith.muli", "arith.addi") };
    let mut out = Vec::new();
    for i in 0..n {
        let mut total = ex(rw, op, acc, i)?;
        for j in 0..group {
            let x = ex(rw, op, a, group * i + j)?;
            let y = ex(rw, op, b, group * i + j)?;
            let (x, y) = (widen(rw, op, x, wide, signed_a), widen(rw, op, y, wide, signed_b));
            let product = make(rw, op, mul, &[x, y], wide);
            total = make(rw, op, add, &[total, product], wide);
        }
        out.push(total);
    }
    assemble(rw, op, &out, result_ty)
}

/// `res[2r + c] = acc[2r + c] + sum over k of a[r*depth + k] * b[c*depth + k]`: the 2×depth by depth×2 product of the matrix instructions.
fn matrix_dot(rw: &mut Rw, op: OpId, acc: ValueId, a: ValueId, b: ValueId, depth: usize, signed_a: bool, signed_b: bool) -> Option<()> {
    let result_ty = rw.module().value(*rw.results(op).first()?).ty;
    let (_, wide) = lanes_of(rw, result_ty)?;
    let float = !int_of(rw, wide);
    let (mul, add) = if float { ("arith.mulf", "arith.addf") } else { ("arith.muli", "arith.addi") };
    let mut out = Vec::new();
    for r in 0..2 {
        for c in 0..2 {
            let mut total = ex(rw, op, acc, 2 * r + c)?;
            for k in 0..depth {
                let x = ex(rw, op, a, r * depth + k)?;
                let y = ex(rw, op, b, c * depth + k)?;
                let (x, y) = (widen(rw, op, x, wide, signed_a), widen(rw, op, y, wide, signed_b));
                let product = make(rw, op, mul, &[x, y], wide);
                total = make(rw, op, add, &[total, product], wide);
            }
            out.push(total);
        }
    }
    assemble(rw, op, &out, result_ty)
}

fn patterns(set: &mut PatternSet) {
    set.on("x86.avx.rsqrt").named("vector-isa").run(|rw, op| {
        let [a] = rw.operands::<1>(op)?;
        let ty = rw.module().value(a).ty;
        let root = make(rw, op, "math.sqrt", &[a], ty);
        let (_, elem) = lanes_of(rw, ty)?;
        let real = dark_lang_common::value_store::Real::new(rug::Integer::from(10), rug::Integer::from(-1), true);
        let id = rw.module().buf.value_store.intern_real(real);
        let inner = rw.ctx().intern_attr(AttrValue::Real(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: elem, span: TokenSpanIndex::INVALID });
        let one = rw.constant(op, typed, elem);
        let ones = make(rw, op, "vector.splat", &[one], ty);
        rw.replace_with(op, OpSpec::new("arith.divf").operands(&[ones, root]).result(ty))
    });
    // `vdpps` with the full mask: the sum of the products of each group of four, in every lane of the group
    set.on("x86.avx.intr.dot").named("vector-isa").run(|rw, op| {
        let [a, b] = rw.operands::<2>(op)?;
        let ty = rw.module().value(a).ty;
        let (n, elem) = lanes_of(rw, ty)?;
        let mut out = Vec::new();
        for g in 0..n / 4 {
            let mut total = None;
            for j in 0..4 {
                let (x, y) = (ex(rw, op, a, 4 * g + j)?, ex(rw, op, b, 4 * g + j)?);
                let p = make(rw, op, "arith.mulf", &[x, y], elem);
                total = Some(match total {
                    None => p,
                    Some(t) => make(rw, op, "arith.addf", &[t, p], elem),
                });
            }
            out.extend(std::iter::repeat(total?).take(4));
        }
        assemble(rw, op, &out, ty)
    });
    for name in ["x86.avx.dot.i8", "x86.avx10.dot.i8"] {
        set.on(name).named("vector-isa").run(|rw, op| {
            let [w, a, b] = rw.operands::<3>(op)?;
            grouped_dot(rw, op, w, a, b, 4, true, true)
        });
    }
    set.on("x86.avx512.dot").named("vector-isa").run(|rw, op| {
        let [src, a, b] = rw.operands::<3>(op)?;
        grouped_dot(rw, op, src, a, b, 2, true, true)
    });
    set.on("x86.avx512.cvt.packed.f32_to_bf16").named("vector-isa").run(|rw, op| {
        let [a] = rw.operands::<1>(op)?;
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        rw.replace_with(op, OpSpec::new("arith.truncf").operand(a).result(ty))
    });
    // the lanes of `a` the mask selects, packed to the front, the rest from `src` (zero when there is none)
    set.on("x86.avx512.mask.compress").named("vector-isa").run(|rw, op| {
        let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        let (k, a) = (*operands.first()?, *operands.get(1)?);
        let ty = rw.module().value(a).ty;
        let (n, elem) = lanes_of(rw, ty)?;
        let float = !int_of(rw, elem);
        let fill = |rw: &mut Rw| -> ValueId {
            let inner = if float {
                let real = dark_lang_common::value_store::Real::new(rug::Integer::from(0), rug::Integer::from(0), true);
                AttrValue::Real(rw.module().buf.value_store.intern_real(real), TokenSpanIndex::INVALID)
            } else {
                AttrValue::Int(rw.module().intern_int(0), TokenSpanIndex::INVALID)
            };
            let inner = rw.ctx().intern_attr(inner);
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: elem, span: TokenSpanIndex::INVALID });
            rw.constant(op, typed, elem)
        };
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        // output lane `i` is the `i`-th selected lane: found as a chain of selects over the source lanes, counting what was selected before
        let mut selected: Vec<ValueId> = Vec::new();
        for j in 0..n {
            selected.push(ex(rw, op, k, j)?);
        }
        let src = operands.get(2).copied();
        let mut out = Vec::new();
        let zero = fill(rw);
        for i in 0..n {
            let mut value = match src {
                Some(s) => ex(rw, op, s, i)?,
                None => zero,
            };
            // lane `j` is output `i` when it is selected and exactly `i` lanes before it are
            for j in (0..n).rev() {
                if j < i {
                    continue;
                }
                let x = ex(rw, op, a, j)?;
                // count of selected lanes before `j`, as an i32
                let i32t = rw.ctx().intern_type(Type::Integer(32));
                let mut count = {
                    let id = rw.module().intern_int(0);
                    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i32t, span: TokenSpanIndex::INVALID });
                    rw.constant(op, typed, i32t)
                };
                for &s in &selected[..j] {
                    let bit = make(rw, op, "arith.extui", &[s], i32t);
                    count = make(rw, op, "arith.addi", &[count, bit], i32t);
                }
                let id = rw.module().intern_int(i as i128);
                let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i32t, span: TokenSpanIndex::INVALID });
                let target = rw.constant(op, typed, i32t);
                let text = rw.module().intern_string("eq");
                let p: AttrId = rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
                let is_here = {
                    let made = rw.create_before(op, OpSpec::new("arith.cmpi").operands(&[count, target]).result(i1).attr("predicate", p));
                    rw.results(made)[0]
                };
                let chosen = make(rw, op, "arith.andi", &[is_here, selected[j]], i1);
                value = make(rw, op, "arith.select", &[chosen, x, value], elem);
            }
            out.push(value);
        }
        assemble(rw, op, &out, ty)
    });
    set.on("arm_neon.intr.smull").named("vector-isa").run(|rw, op| {
        let [a, b] = rw.operands::<2>(op)?;
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        let (x, y) = (make(rw, op, "arith.extsi", &[a], ty), make(rw, op, "arith.extsi", &[b], ty));
        rw.replace_with(op, OpSpec::new("arith.muli").operands(&[x, y]).result(ty))
    });
    for name in ["arm_neon.intr.sdot", "arm_neon.2d.sdot"] {
        set.on(name).named("vector-isa").run(|rw, op| {
            let [acc, a, b] = rw.operands::<3>(op)?;
            grouped_dot(rw, op, acc, a, b, 4, true, true)
        });
    }
    set.on("arm_neon.intr.smmla").named("vector-isa").run(|rw, op| {
        let [acc, a, b] = rw.operands::<3>(op)?;
        matrix_dot(rw, op, acc, a, b, 8, true, true)
    });
    set.on("arm_neon.intr.ummla").named("vector-isa").run(|rw, op| {
        let [acc, a, b] = rw.operands::<3>(op)?;
        matrix_dot(rw, op, acc, a, b, 8, false, false)
    });
    set.on("arm_neon.intr.usmmla").named("vector-isa").run(|rw, op| {
        let [acc, a, b] = rw.operands::<3>(op)?;
        matrix_dot(rw, op, acc, a, b, 8, false, true)
    });
    set.on("arm_neon.intr.bfmmla").named("vector-isa").run(|rw, op| {
        let [acc, a, b] = rw.operands::<3>(op)?;
        matrix_dot(rw, op, acc, a, b, 4, true, true)
    });
}
