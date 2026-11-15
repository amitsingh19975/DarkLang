//! The composite ops of `spirv`: structs, arrays, vectors and matrices as values. `!spirv.struct<(f32, i32)>` is a struct with the fields `0` and `1`, `!spirv.array<4 x f32>` an
//! `array`, and `!spirv.matrix<3 x vector<2xf32>>` an array of its columns (see `types` in `spirv.rs`), so these lower to `struct.*`, `array.*` and `vector.*` ops.
//!
//! ```text
//! %c = spirv.CompositeConstruct %a, %b : (f32, f32) -> vector<2xf32>        %x = spirv.CompositeExtract %c[1 : i32] : vector<2xf32>
//! %d = spirv.CompositeInsert %x, %c[0 : i32] : f32 into vector<2xf32>       %v = spirv.VectorExtractDynamic %c[%i] : vector<2xf32>, i32
//! %w = spirv.VectorInsertDynamic %x, %c[%i] : vector<2xf32>, i32            %s = spirv.VectorShuffle [1 : i32, 0 : i32] %c, %c : vector<2xf32>, vector<2xf32> -> vector<2xf32>
//! %p = spirv.Dot %c, %c : vector<2xf32> -> f32                              %m = spirv.OuterProduct %c, %c : vector<2xf32>, vector<2xf32> -> !spirv.matrix<2 x vector<2xf32>>
//! %t = spirv.Transpose %m : !spirv.matrix<2 x vector<2xf32>> -> !spirv.matrix<2 x vector<2xf32>>
//! %r = spirv.MatrixTimesVector %m, %c : !spirv.matrix<2 x vector<2xf32>>, vector<2xf32> -> vector<2xf32>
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
            types::Type,
        },
        rewrite::{OpSpec, PatternSet, Rewriter},
    },
};

type Rw<'a, 'b> = Rewriter<'a, 'b>;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Construct,
    Extract,
    Insert,
    ExtractDynamic,
    InsertDynamic,
    Shuffle,
    Dot,
    Outer,
    Transpose,
    MatrixTimesMatrix,
    MatrixTimesScalar,
    MatrixTimesVector,
    VectorTimesMatrix,
    VectorTimesScalar,
}

const OPS: &[(&str, Kind)] = &[
    ("spirv.CompositeConstruct", Kind::Construct),
    ("spirv.CompositeExtract", Kind::Extract),
    ("spirv.CompositeInsert", Kind::Insert),
    ("spirv.VectorExtractDynamic", Kind::ExtractDynamic),
    ("spirv.VectorInsertDynamic", Kind::InsertDynamic),
    ("spirv.VectorShuffle", Kind::Shuffle),
    ("spirv.Dot", Kind::Dot),
    ("spirv.OuterProduct", Kind::Outer),
    ("spirv.Transpose", Kind::Transpose),
    ("spirv.MatrixTimesMatrix", Kind::MatrixTimesMatrix),
    ("spirv.MatrixTimesScalar", Kind::MatrixTimesScalar),
    ("spirv.MatrixTimesVector", Kind::MatrixTimesVector),
    ("spirv.VectorTimesMatrix", Kind::VectorTimesMatrix),
    ("spirv.VectorTimesScalar", Kind::VectorTimesScalar),
];

fn kind_of(name: &str) -> Option<Kind> {
    OPS.iter().find(|(n, _)| *n == name).map(|(_, k)| *k)
}

pub(super) fn names() -> impl Iterator<Item = &'static str> {
    OPS.iter().map(|(n, _)| *n)
}

// MARK: Syntax

/// `[1 : i32, 2 : i32]`
fn attr_list(p: &mut Parser) {
    let m = p.start();
    if p.expect(LBracket) {
        p.delimited(RBracket, Some(Comma), |p| {
            p.attr_value();
        });
    }
    m.complete(p, NodeKind::ExprList);
}

pub(super) fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    let Some(kind) = kind_of(name) else { return CstParserResult::Skip };
    match kind {
        // `%c[0 : i32, 1 : i32] : T`
        Kind::Extract => {
            p.value_use();
            attr_list(p);
            p.opt_attr_dict();
            p.colon_type();
        }
        // `%obj, %c[0 : i32] : O into T`
        Kind::Insert => {
            p.operands();
            attr_list(p);
            p.opt_attr_dict();
            p.colon_type();
            p.opt_keyword("into");
            p.ty();
        }
        // `%v[%i] : vector<4xf32>, i32` and `%x, %v[%i] : vector<4xf32>, i32`
        Kind::ExtractDynamic | Kind::InsertDynamic => {
            p.operands();
            p.operands_in(LBracket, RBracket);
            p.opt_attr_dict();
            p.colon_types();
        }
        // `[1 : i32, 0 : i32] %a, %b : vector<4xf32>, vector<2xf32> -> vector<2xf32>`
        Kind::Shuffle => {
            p.opt_attr_dict();
            attr_list(p);
            p.operands();
            p.colon_types();
            if p.eat(Arrow) {
                p.ty();
            }
        }
        _ => {
            p.operands();
            p.opt_attr_dict();
            if p.at(Colon) {
                p.colon_types();
            }
            if p.eat(Arrow) {
                p.ty();
            }
        }
    }
    CstParserResult::Success
}

fn is_type_node(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType)
}

/// The operands in the order they are written: the plain ones, and those between brackets.
fn written_operands(cx: &mut OpConv) -> Vec<crate::parser::cst::NodeId> {
    let mut uses = Vec::new();
    for n in cx.nodes() {
        match cx.kind(n) {
            NodeKind::ValueUse => uses.push(n),
            NodeKind::OperandList => uses.extend(cx.children(n).into_iter().filter(|&c| cx.kind(c) == NodeKind::ValueUse)),
            _ => {}
        }
    }
    uses
}

/// The type of what a walk down `indices` reaches in `ty`.
fn walk(ctx: &crate::parser::ir::context::Context, mut ty: TypeId, indices: &[i64]) -> Option<TypeId> {
    for &i in indices {
        ty = match ctx.get_type(ty.base())? {
            Type::Aggregate { fields, .. } => fields.get(usize::try_from(i).ok()?)?.ty,
            Type::Array { elem, .. } | Type::Vector { elem, .. } => *elem,
            _ => return None,
        };
    }
    Some(ty)
}

fn int_of(ctx: &crate::parser::ir::context::Context, module: &crate::parser::ir::module::Module, v: &AttrValue) -> Option<i64> {
    match v {
        AttrValue::Int(id, _) => module.integer(*id)?.to_i64(),
        AttrValue::Typed { value, .. } => int_of(ctx, module, ctx.get_attr(*value)?),
        _ => None,
    }
}

/// The element of a composite that `n` operands construct.
fn part_type(cx: &OpConv, composite: TypeId, i: usize) -> Option<TypeId> {
    match cx.type_of(composite)? {
        Type::Aggregate { fields, .. } => fields.get(i).map(|f| f.ty),
        Type::Array { elem, .. } | Type::Vector { elem, .. } => Some(elem),
        _ => None,
    }
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    let Some(kind) = kind_of(name) else { return ConvertResult::Skip };
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.add_flags(OpFlags::PURE);
    let uses = written_operands(cx);
    // the types after the colon, and the one after the arrow or `into`
    let listed = cx.colon_types();
    let after = cx.nodes().into_iter().filter(|&n| is_type_node(cx.kind(n))).last().map(|n| cx.ty(n));
    // `: (a, b) -> c` is one function type
    let (inputs, result_written): (Vec<TypeId>, Option<TypeId>) = match listed.as_slice() {
        [one] => match cx.type_of(*one) {
            Some(Type::Func(sig)) => (sig.inputs.to_vec(), sig.outputs.first().copied()),
            _ => (listed.clone(), after),
        },
        _ => (listed.clone(), after),
    };
    // the indices written in brackets
    let mut indices: Vec<AttrValue> = Vec::new();
    let mut written: Vec<crate::parser::cst::NodeId> = Vec::new();
    for n in cx.nodes() {
        if cx.kind(n) == NodeKind::ExprList {
            for c in cx.children(n) {
                if cx.kind(c) == NodeKind::AttrValue {
                    written.push(c);
                    let id = cx.attr(c);
                    if let Some(v) = cx.ctx().get_attr(id).cloned() {
                        indices.push(v);
                    }
                }
            }
        }
    }
    let ints: Vec<i64> = written
        .iter()
        .filter_map(|&n| {
            let text = cx.text_of(n);
            let digits: String = text.trim().chars().take_while(|c| c.is_ascii_digit() || *c == '-').collect();
            digits.parse::<i64>().ok()
        })
        .collect();
    let first = inputs.first().copied();
    let (operand_types, result): (Vec<Option<TypeId>>, Option<TypeId>) = match kind {
        Kind::Construct => match result_written {
            Some(r) if inputs.len() == uses.len() => (inputs.iter().map(|&t| Some(t)).collect(), Some(r)),
            // `%a, %b : vector<2xf32>`: each operand is a part
            _ => {
                let whole = first;
                let parts = (0..uses.len()).map(|i| whole.and_then(|w| part_type(cx, w, i))).collect();
                (parts, whole)
            }
        },
        Kind::Extract => (vec![first], first.and_then(|t| walk(cx.ctx(), t, &ints))),
        Kind::Insert => (vec![first, result_written], result_written),
        Kind::ExtractDynamic => (vec![first, inputs.get(1).copied()], first.and_then(|t| part_type(cx, t, 0))),
        Kind::InsertDynamic => (vec![first.and_then(|t| part_type(cx, t, 0)), first, inputs.get(1).copied()], first),
        Kind::Shuffle => (vec![first, inputs.get(1).copied()], result_written),
        Kind::Dot => (vec![first, first], result_written),
        Kind::Outer | Kind::MatrixTimesMatrix | Kind::MatrixTimesVector | Kind::VectorTimesMatrix => {
            (vec![first, inputs.get(1).copied()], result_written)
        }
        Kind::Transpose => (vec![first], result_written),
        Kind::MatrixTimesScalar => (vec![first, inputs.get(1).copied()], first),
        Kind::VectorTimesScalar => {
            let scalar = result_written.or(first).and_then(|t| part_type(cx, t, 0));
            (vec![first, scalar], result_written.or(first))
        }
    };
    for (&u, want) in uses.iter().zip(operand_types.iter().chain(std::iter::repeat(&None))) {
        cx.operand(u, *want);
    }
    if !indices.is_empty() {
        let list = cx.intern_attr(AttrValue::List(indices, TokenSpanIndex::INVALID));
        cx.set_attr(if kind == Kind::Shuffle { "components" } else { "indices" }, list);
    }
    let Some(result) = result else {
        let at = cx.at();
        cx.unsupported(at, "a composite op whose types are not written");
        return ConvertResult::Success;
    };
    cx.results(&[result]);
    ConvertResult::Success
}

// MARK: Lowering

pub(super) fn patterns(set: &mut PatternSet) {
    for &(name, kind) in OPS {
        set.on(name).named("spirv-composite").run(move |rw, op| lower(rw, op, kind));
    }
}

fn made(rw: &mut Rw, op: OpId, spec: OpSpec) -> ValueId {
    let o = rw.create_before(op, spec);
    rw.results(o)[0]
}

fn str_attr(rw: &Rw, text: &str) -> AttrId {
    let id = rw.module().intern_string(text);
    rw.ctx().intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID))
}

pub(super) fn index_k(rw: &mut Rw, op: OpId, n: usize) -> ValueId {
    let index = rw.ctx().intern_type(Type::Index);
    let id = rw.module().intern_int(n as i128);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
    rw.constant(op, typed, index)
}

fn ty_of(rw: &Rw, v: ValueId) -> TypeId {
    rw.module().value(v).ty
}

/// (`true` for an array or struct, the type of part `i`, the number of parts) of a composite.
fn parts(rw: &Rw, ty: TypeId) -> Option<(Shape, usize)> {
    match rw.ctx().get_type(ty.base())? {
        Type::Aggregate { fields, .. } => Some((Shape::Struct, fields.len())),
        Type::Array { len, .. } => Some((Shape::Array, len.value()? as usize)),
        Type::Vector { dims, .. } => Some((Shape::Vector, match dims.first()? {
            crate::parser::ir::types::VecDim::Fixed(n) => *n as usize,
            _ => return None,
        })),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Struct,
    Array,
    Vector,
}

fn part_ty(rw: &Rw, ty: TypeId, i: usize) -> Option<TypeId> {
    match rw.ctx().get_type(ty.base())? {
        Type::Aggregate { fields, .. } => fields.get(i).map(|f| f.ty),
        Type::Array { elem, .. } | Type::Vector { elem, .. } => Some(*elem),
        _ => None,
    }
}

/// Part `i` of `composite`.
fn get(rw: &mut Rw, op: OpId, composite: ValueId, i: usize) -> Option<ValueId> {
    let ty = ty_of(rw, composite);
    let part = part_ty(rw, ty, i)?;
    Some(match parts(rw, ty)?.0 {
        Shape::Struct => {
            let f = str_attr(rw, &i.to_string());
            made(rw, op, OpSpec::new("struct.extract").operand(composite).result(part).attr("field", f))
        }
        Shape::Array => {
            let f = str_attr(rw, &i.to_string());
            made(rw, op, OpSpec::new("array.extract").operand(composite).result(part).attr("field", f))
        }
        Shape::Vector => {
            let at = index_k(rw, op, i);
            made(rw, op, OpSpec::new("vector.extractelement").operands(&[composite, at]).result(part))
        }
    })
}

/// `composite` with part `i` replaced.
fn put(rw: &mut Rw, op: OpId, value: ValueId, composite: ValueId, i: usize) -> Option<ValueId> {
    let ty = ty_of(rw, composite);
    Some(match parts(rw, ty)?.0 {
        Shape::Struct | Shape::Array => {
            let f = str_attr(rw, &i.to_string());
            let name = if parts(rw, ty)?.0 == Shape::Struct { "struct.insert" } else { "array.insert" };
            made(rw, op, OpSpec::new(name).operands(&[value, composite]).result(ty).attr("field", f))
        }
        Shape::Vector => {
            let at = index_k(rw, op, i);
            made(rw, op, OpSpec::new("vector.insertelement").operands(&[value, composite, at]).result(ty))
        }
    })
}

/// The scalars of a vector.
fn scalars(rw: &mut Rw, op: OpId, v: ValueId) -> Option<Vec<ValueId>> {
    let (_, n) = parts(rw, ty_of(rw, v))?;
    (0..n).map(|i| get(rw, op, v, i)).collect()
}

fn vector_of(rw: &mut Rw, op: OpId, items: &[ValueId], ty: TypeId) -> ValueId {
    made(rw, op, OpSpec::new("vector.from_elements").operands(items).result(ty))
}

fn splat(rw: &mut Rw, op: OpId, scalar: ValueId, ty: TypeId) -> ValueId {
    made(rw, op, OpSpec::new("vector.splat").operand(scalar).result(ty))
}

fn indices_of(rw: &Rw, op: OpId, key: &str) -> Option<Vec<i64>> {
    match rw.m().attr(op, key)? {
        AttrValue::List(items, _) => items.iter().map(|v| int_of(rw.ctx(), rw.module(), v)).collect(),
        _ => None,
    }
}

/// `column * scalar`, and the sum of such products: the float ops of the matrix algebra.
fn scaled(rw: &mut Rw, op: OpId, column: ValueId, scalar: ValueId) -> ValueId {
    let ty = ty_of(rw, column);
    let by = splat(rw, op, scalar, ty);
    made(rw, op, OpSpec::new("arith.mulf").operands(&[column, by]).result(ty))
}

/// `matrix * vector`: the columns scaled by the components of the vector, added.
fn matrix_times_vector(rw: &mut Rw, op: OpId, matrix: ValueId, vector: ValueId) -> Option<ValueId> {
    let (_, columns) = parts(rw, ty_of(rw, matrix))?;
    let mut sum: Option<ValueId> = None;
    for j in 0..columns {
        let column = get(rw, op, matrix, j)?;
        let component = get(rw, op, vector, j)?;
        let term = scaled(rw, op, column, component);
        sum = Some(match sum {
            None => term,
            Some(acc) => {
                let ty = ty_of(rw, term);
                made(rw, op, OpSpec::new("arith.addf").operands(&[acc, term]).result(ty))
            }
        });
    }
    sum
}

fn lower(rw: &mut Rw, op: OpId, kind: Kind) -> Option<()> {
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let result = *rw.results(op).first()?;
    let ty = ty_of(rw, result);
    match kind {
        Kind::Construct => {
            let (shape, _) = parts(rw, ty)?;
            match shape {
                Shape::Struct => rw.replace_with(op, OpSpec::new("struct.make").operands(&operands).result(ty)),
                Shape::Array => rw.replace_with(op, OpSpec::new("array.make").operands(&operands).result(ty)),
                Shape::Vector => {
                    // some of the operands may be vectors: their components, in order
                    let mut items = Vec::new();
                    for &v in &operands {
                        if matches!(rw.ctx().get_type(ty_of(rw, v).base())?, Type::Vector { .. }) {
                            items.extend(scalars(rw, op, v)?);
                        } else {
                            items.push(v);
                        }
                    }
                    rw.replace_with(op, OpSpec::new("vector.from_elements").operands(&items).result(ty))
                }
            }
        }
        Kind::Extract => {
            let mut current = *operands.first()?;
            let path = indices_of(rw, op, "indices")?;
            let (last, init) = path.split_last()?;
            for &i in init {
                current = get(rw, op, current, usize::try_from(i).ok()?)?;
            }
            let v = get(rw, op, current, usize::try_from(*last).ok()?)?;
            rw.replace(op, &[v])
        }
        Kind::Insert => {
            let [object, composite] = <[ValueId; 2]>::try_from(operands).ok()?;
            let path = indices_of(rw, op, "indices")?;
            // the containers on the way down, then each takes the new part on the way up
            let mut chain = vec![composite];
            for &i in &path[..path.len().checked_sub(1)?] {
                chain.push(get(rw, op, *chain.last()?, usize::try_from(i).ok()?)?);
            }
            let mut new = object;
            for (depth, &i) in path.iter().enumerate().rev() {
                new = put(rw, op, new, chain[depth], usize::try_from(i).ok()?)?;
            }
            rw.replace(op, &[new])
        }
        Kind::ExtractDynamic => {
            let [v, i] = <[ValueId; 2]>::try_from(operands).ok()?;
            let index = rw.ctx().intern_type(Type::Index);
            let at = made(rw, op, OpSpec::new("arith.index_cast").operand(i).result(index));
            rw.replace_with(op, OpSpec::new("vector.extractelement").operands(&[v, at]).result(ty))
        }
        Kind::InsertDynamic => {
            let [x, v, i] = <[ValueId; 3]>::try_from(operands).ok()?;
            let index = rw.ctx().intern_type(Type::Index);
            let at = made(rw, op, OpSpec::new("arith.index_cast").operand(i).result(index));
            rw.replace_with(op, OpSpec::new("vector.insertelement").operands(&[x, v, at]).result(ty))
        }
        Kind::Shuffle => {
            let [a, b] = <[ValueId; 2]>::try_from(operands).ok()?;
            let components = rw.m().attr(op, "components")?.clone();
            let AttrValue::List(items, span) = components else { return None };
            // 0xFFFFFFFF is a component nothing says anything about: any will do
            let mask: Vec<AttrValue> = items
                .iter()
                .map(|v| {
                    let n = int_of(rw.ctx(), rw.module(), v).unwrap_or(0);
                    let n = if n == 0xFFFF_FFFF || n < 0 { 0 } else { n };
                    AttrValue::Int(rw.module().intern_int(i128::from(n)), TokenSpanIndex::INVALID)
                })
                .collect();
            let mask = rw.ctx().intern_attr(AttrValue::List(mask, span));
            rw.replace_with(op, OpSpec::new("vector.shuffle").operands(&[a, b]).result(ty).attr("mask", mask))
        }
        Kind::Dot => {
            let [a, b] = <[ValueId; 2]>::try_from(operands).ok()?;
            let vty = ty_of(rw, a);
            let product = made(rw, op, OpSpec::new("arith.mulf").operands(&[a, b]).result(vty));
            let k = str_attr(rw, "add");
            rw.replace_with(op, OpSpec::new("vector.reduction").operand(product).result(ty).attr("kind", k))
        }
        Kind::Outer => {
            // column `j` is the first vector times component `j` of the second
            let [a, b] = <[ValueId; 2]>::try_from(operands).ok()?;
            let (_, columns) = parts(rw, ty)?;
            let mut made_columns = Vec::new();
            for j in 0..columns {
                let component = get(rw, op, b, j)?;
                made_columns.push(scaled(rw, op, a, component));
            }
            rw.replace_with(op, OpSpec::new("array.make").operands(&made_columns).result(ty))
        }
        Kind::Transpose => {
            let [m] = <[ValueId; 1]>::try_from(operands).ok()?;
            let (_, columns) = parts(rw, ty_of(rw, m))?;
            let (_, rows) = parts(rw, ty)?;
            let column_ty = part_ty(rw, ty, 0)?;
            let source: Vec<Vec<ValueId>> = (0..columns).map(|j| get(rw, op, m, j).and_then(|c| scalars(rw, op, c))).collect::<Option<_>>()?;
            let mut out = Vec::new();
            for r in 0..rows {
                let row: Vec<ValueId> = source.iter().map(|c| c[r]).collect();
                out.push(vector_of(rw, op, &row, column_ty));
            }
            rw.replace_with(op, OpSpec::new("array.make").operands(&out).result(ty))
        }
        Kind::MatrixTimesScalar => {
            let [m, s] = <[ValueId; 2]>::try_from(operands).ok()?;
            let (_, columns) = parts(rw, ty)?;
            let mut out = Vec::new();
            for j in 0..columns {
                let column = get(rw, op, m, j)?;
                out.push(scaled(rw, op, column, s));
            }
            rw.replace_with(op, OpSpec::new("array.make").operands(&out).result(ty))
        }
        Kind::MatrixTimesVector => {
            let [m, v] = <[ValueId; 2]>::try_from(operands).ok()?;
            let r = matrix_times_vector(rw, op, m, v)?;
            rw.replace(op, &[r])
        }
        Kind::VectorTimesMatrix => {
            // component `i` is the dot product of the vector and column `i`
            let [v, m] = <[ValueId; 2]>::try_from(operands).ok()?;
            let (_, columns) = parts(rw, ty_of(rw, m))?;
            let scalar = part_ty(rw, ty, 0)?;
            let k = str_attr(rw, "add");
            let mut out = Vec::new();
            for i in 0..columns {
                let column = get(rw, op, m, i)?;
                let vty = ty_of(rw, v);
                let product = made(rw, op, OpSpec::new("arith.mulf").operands(&[v, column]).result(vty));
                out.push(made(rw, op, OpSpec::new("vector.reduction").operand(product).result(scalar).attr("kind", k)));
            }
            rw.replace_with(op, OpSpec::new("vector.from_elements").operands(&out).result(ty))
        }
        Kind::MatrixTimesMatrix => {
            let [a, b] = <[ValueId; 2]>::try_from(operands).ok()?;
            let (_, columns) = parts(rw, ty)?;
            let mut out = Vec::new();
            for j in 0..columns {
                let column = get(rw, op, b, j)?;
                out.push(matrix_times_vector(rw, op, a, column)?);
            }
            rw.replace_with(op, OpSpec::new("array.make").operands(&out).result(ty))
        }
        Kind::VectorTimesScalar => {
            let [v, s] = <[ValueId; 2]>::try_from(operands).ok()?;
            let r = scaled(rw, op, v, s);
            rw.replace(op, &[r])
        }
    }
}
