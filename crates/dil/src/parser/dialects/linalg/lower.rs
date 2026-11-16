//! `linalg` on buffers to `scf` loops, `memref` loads and stores, and `arith`: every op is a loop nest over its iteration space (the sequential
//! `scf.for`, so a reduction is right), loading what it reads, computing, and storing what it writes.

use crate::parser::{
    dialects::affine::{AffineExpr, AffineMapId, AffineStore, MAP_KIND},
    ir::{
        attr::AttrValue,
        ids::{BlockId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::{Dim, Type},
    },
    rewrite::{OpSpec, PatternSet, Rewriter},
};

mod random_winograd;

type Rw<'a, 'b> = Rewriter<'a, 'b>;

/// Which iteration dimension each subscript of an operand is (a scalar has no subscripts).
/// A term that is a constant, not a dimension.
const CONSTANT: usize = usize::MAX;

/// The iteration dimensions a subscript is the sum of, each with its factor (`oh * 2 + kh` is `[(1, 2), (4, 1)]`); empty is the constant 0.
type Sub = Vec<(usize, i64)>;
type Access = Vec<Sub>;

fn pure(d: usize) -> Sub {
    vec![(d, 1)]
}

fn dims_of(v: &[usize]) -> Access {
    v.iter().map(|&d| pure(d)).collect()
}

/// What the body computes from the values loaded (`ins`, then the `outs` as they were), for the values stored (`outs`).
#[derive(Clone, Copy)]
enum Body {
    /// The first value.
    Copy,
    Binary(&'static str),
    Unary(&'static str),
    /// `out + a * b`
    MulAdd,
    /// `combine(out, in)`: a pooling window's sum, maximum or minimum.
    Fold(&'static str),
    /// `out + (a - a_zero_point) * (b - b_zero_point)`: the inputs are `a`, `b`, the two zero points.
    QMulAdd,
    /// `c ? a : b`
    Select,
    /// `exp(a - b)`
    ExpSub,
    /// `out + (a * a_scale) * (b * b_scale)`: the inputs are `a`, `a_scale`, `b`, `b_scale`.
    ScaledMulAdd,
    /// `out + a * b * c`: the product of three inputs (the two matrices and the data of a Winograd transform).
    Mul3Add,
}

struct Plan {
    dims: usize,
    /// One access per operand (`ins` then `outs`); a scalar has none.
    access: Vec<Access>,
    body: Body,
    /// Whether the outputs are read (a reduction).
    reads_out: bool,
    /// Operands that give only a size (a pooling window), not read.
    skip: &'static [usize],
}

pub(super) fn patterns(set: &mut PatternSet) {
    for name in [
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
    ]
    .into_iter()
    .chain(extra_names())
    {
        set.on(name).named("linalg-to-loops").run(move |rw, op| lower(rw, op, name));
    }
    for name in ["linalg.contract", "linalg.scaled_contract"] {
        set.on(name).named("linalg-contract-to-loops").run(move |rw, op| lower_contract(rw, op, name));
    }
    set.on("linalg.softmax").named("linalg-softmax-to-loops").run(lower_softmax);
    set.on("linalg.fill_rng_2d").named("linalg-fill-rng-to-loops").run(random_winograd::lower_fill_rng);
    for name in ["linalg.winograd_filter_transform", "linalg.winograd_input_transform", "linalg.winograd_output_transform"] {
        set.on(name).named("linalg-winograd-to-loops").run(move |rw, op| random_winograd::lower_winograd(rw, op, name));
    }
    set.on("linalg.broadcast").named("linalg-to-loops").run(|rw, op| lower(rw, op, "linalg.broadcast"));
    set.on("linalg.generic").named("linalg-generic-to-loops").run(lower_generic);
    set.on("linalg.map").named("linalg-map-to-loops").run(lower_map);
    set.on("linalg.reduce").named("linalg-reduce-to-loops").run(lower_reduce);
}

fn operands_of(rw: &Rw, op: OpId) -> Vec<ValueId> {
    rw.module().op(op).operands.iter().map(|u| u.value).collect()
}

fn type_of(rw: &Rw, v: ValueId) -> Option<Type> {
    rw.ctx().get_type(rw.module().value(v).ty.base()).cloned()
}

/// The dimensions and element of a memref value.
fn memref(rw: &Rw, v: ValueId) -> Option<(Vec<Dim>, TypeId)> {
    match type_of(rw, v)? {
        Type::Memref { elem, dims, .. } => Some((dims.to_vec(), elem)),
        _ => None,
    }
}

/// The ints of the list attribute `key`.
fn ints(rw: &Rw, op: OpId, key: &str) -> Option<Vec<usize>> {
    let ctx = rw.ctx();
    let attr = match rw.m().attr(op, key)? {
        AttrValue::DenseArray { values, .. } | AttrValue::List(values, _) => values,
        // `strides = dense<[2, 2]> : tensor<2xi64>`
        AttrValue::Dense { data, .. } => {
            use crate::parser::ir::{attr::DenseData, dense::unpack_int};
            return match data {
                DenseData::Splat(v) => match &**v {
                    AttrValue::Int(id, _) => rw.module().integer(*id).and_then(|n| n.to_usize()).map(|n| vec![n; 3]),
                    _ => None,
                },
                DenseData::Packed { count, .. } => (0..*count).map(|i| unpack_int(ctx, data, i).and_then(|v| usize::try_from(v).ok())).collect(),
                _ => None,
            };
        }
        _ => return None,
    };
    attr.iter()
        .map(|v| match v {
            AttrValue::Int(id, _) => rw.module().integer(*id).and_then(|n| n.to_usize()),
            AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
                AttrValue::Int(id, _) => rw.module().integer(*id).and_then(|n| n.to_usize()),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

/// The word of `kind=#linalg.elementwise_kind<add>`.
fn elementwise_kind(rw: &Rw, op: OpId) -> Option<String> {
    let AttrValue::Dialect { body, .. } = rw.m().attr(op, "kind")? else { return None };
    match rw.ctx().get_attr(*body)? {
        AttrValue::List(items, _) => match items.first()? {
            AttrValue::Id(id, _) => Some(rw.module().get_ident(*id).to_owned()),
            AttrValue::Str(id, _) => Some(rw.module().get_string(*id).to_owned()),
            _ => None,
        },
        _ => None,
    }
}

fn lower(rw: &mut Rw, op: OpId, name: &str) -> Option<()> {
    let operands = operands_of(rw, op);
    // buffers only: an op on tensors has no lowering here
    if !rw.module().op(op).results.is_empty() {
        return None;
    }
    let ranks: Vec<Option<usize>> = operands.iter().map(|&v| memref(rw, v).map(|(d, _)| d.len())).collect();
    let rank_of = |i: usize| ranks.get(i).copied().flatten();
    let identity = |n: usize| dims_of(&(0..n).collect::<Vec<_>>());
    let plan = match name {
        "linalg.fill" => {
            let r = rank_of(1)?;
            Plan { dims: r, access: vec![vec![], identity(r)], body: Body::Copy, reads_out: false, skip: &[] }
        }
        "linalg.copy" => {
            let r = rank_of(1)?;
            Plan { dims: r, access: vec![identity(r), identity(r)], body: Body::Copy, reads_out: false, skip: &[] }
        }
        "linalg.elementwise" => {
            let kind = elementwise_kind(rw, op)?;
            let n_in = operands.len().checked_sub(1)?;
            let r = rank_of(n_in)?;
            let body = match (kind.as_str(), n_in) {
                ("add" | "sub" | "mul" | "div" | "div_unsigned" | "max" | "min" | "max_signed" | "min_signed" | "max_unsigned" | "min_unsigned" | "powf", 2) => {
                    Body::Binary(match kind.as_str() {
                        "add" => "add",
                        "sub" => "sub",
                        "mul" => "mul",
                        "div" => "div",
                        "div_unsigned" => "div_unsigned",
                        "max" | "max_signed" => "max",
                        "min" | "min_signed" => "min",
                        "max_unsigned" => "max_unsigned",
                        "min_unsigned" => "min_unsigned",
                        _ => "powf",
                    })
                }
                ("exp" | "log" | "abs" | "negf" | "sqrt" | "ceil" | "floor" | "reciprocal" | "round" | "rsqrt" | "square" | "tanh" | "erf", 1) => {
                    Body::Unary(match kind.as_str() {
                        "exp" => "exp",
                        "log" => "log",
                        "abs" => "abs",
                        "negf" => "negf",
                        "sqrt" => "sqrt",
                        "ceil" => "ceil",
                        "reciprocal" => "reciprocal",
                        "round" => "round",
                        "rsqrt" => "rsqrt",
                        "square" => "square",
                        "tanh" => "tanh",
                        "erf" => "erf",
                        _ => "floor",
                    })
                }
                ("select", 3) => Body::Select,
                _ => return None,
            };
            let mut access = vec![identity(r); n_in + 1];
            // a scalar input has no subscripts
            for (i, a) in access.iter_mut().enumerate().take(n_in) {
                if rank_of(i).is_none() {
                    a.clear();
                }
            }
            Plan { dims: r, access, body, reads_out: false, skip: &[] }
        }
        // C[m, n] += A[m, k] * B[k, n]  with the iteration space (m, n, k)
        "linalg.matmul" => Plan { dims: 3, access: vec![dims_of(&[0, 2]), dims_of(&[2, 1]), dims_of(&[0, 1])], body: Body::MulAdd, reads_out: true, skip: &[] },
        // y[m] += A[m, k] * x[k]
        "linalg.matvec" => Plan { dims: 2, access: vec![dims_of(&[0, 1]), dims_of(&[1]), dims_of(&[0])], body: Body::MulAdd, reads_out: true, skip: &[] },
        // y[n] += x[k] * B[k, n]
        "linalg.vecmat" => Plan { dims: 2, access: vec![dims_of(&[1]), dims_of(&[1, 0]), dims_of(&[0])], body: Body::MulAdd, reads_out: true, skip: &[] },
        // c[] += a[k] * b[k]
        "linalg.dot" => Plan { dims: 1, access: vec![dims_of(&[0]), dims_of(&[0]), vec![]], body: Body::MulAdd, reads_out: true, skip: &[] },
        // C[b, m, n] += A[b, m, k] * B[b, k, n]  with (b, m, n, k)
        "linalg.batch_matmul" => Plan {
            dims: 4,
            access: vec![dims_of(&[0, 1, 3]), dims_of(&[0, 3, 2]), dims_of(&[0, 1, 2])],
            body: Body::MulAdd,
            reads_out: true,
            skip: &[],
        },
        // out[i0, i1, …] = in[…] with the input's subscript d of the output's dimension permutation[d]
        "linalg.transpose" => {
            let permutation = ints(rw, op, "permutation")?;
            let r = permutation.len();
            // output dimension `j` is input dimension `permutation[j]`, so the input subscript `permutation[j]` is iteration dimension `j`
            let mut input = vec![0; r];
            for (j, &p) in permutation.iter().enumerate() {
                *input.get_mut(p)? = j;
            }
            Plan { dims: r, access: vec![dims_of(&input), identity(r)], body: Body::Copy, reads_out: false, skip: &[] }
        }
        // out[…] = in[the output's dimensions that are not in `dimensions`]
        "linalg.broadcast" => {
            let added = ints(rw, op, "dimensions")?;
            let r = rank_of(1)?;
            let kept: Vec<usize> = (0..r).filter(|d| !added.contains(d)).collect();
            Plan { dims: r, access: vec![dims_of(&kept), identity(r)], body: Body::Copy, reads_out: false, skip: &[] }
        }
        "linalg.conv_1d" => Plan { dims: 2, access: vec![vec![vec![(0, 1), (1, 1)]], dims_of(&[1]), dims_of(&[0])], body: Body::MulAdd, reads_out: true, skip: &[] },
        "linalg.conv_2d" => Plan {
            dims: 4,
            access: vec![vec![vec![(0, 1), (2, 1)], vec![(1, 1), (3, 1)]], dims_of(&[2, 3]), dims_of(&[0, 1])],
            body: Body::MulAdd,
            reads_out: true,
            skip: &[],
        },
        "linalg.conv_2d_nhwc_hwcf" | "linalg.pooling_nhwc_sum" | "linalg.pooling_nhwc_max" | "linalg.pooling_nhwc_min" => {
            let strides = ints(rw, op, "strides").unwrap_or_else(|| vec![1, 1]);
            let dilations = ints(rw, op, "dilations").unwrap_or_else(|| vec![1, 1]);
            let (sh, sw, dh, dw) = (*strides.first()? as i64, *strides.get(1)? as i64, *dilations.first()? as i64, *dilations.get(1)? as i64);
            if name == "linalg.conv_2d_nhwc_hwcf" {
                // dimensions (n, oh, ow, f, kh, kw, c)
                Plan {
                    dims: 7,
                    access: vec![
                        vec![pure(0), vec![(1, sh), (4, dh)], vec![(2, sw), (5, dw)], pure(6)],
                        dims_of(&[4, 5, 6, 3]),
                        dims_of(&[0, 1, 2, 3]),
                    ],
                    body: Body::MulAdd,
                    reads_out: true,
                    skip: &[],
                }
            } else {
                // dimensions (n, oh, ow, c, kh, kw); the window operand only gives the size of the window
                Plan {
                    dims: 6,
                    access: vec![
                        vec![pure(0), vec![(1, sh), (4, dh)], vec![(2, sw), (5, dw)], pure(3)],
                        dims_of(&[4, 5]),
                        dims_of(&[0, 1, 2, 3]),
                    ],
                    body: Body::Fold(match name {
                        "linalg.pooling_nhwc_sum" => "sum",
                        "linalg.pooling_nhwc_max" => "max",
                        _ => "min",
                    }),
                    reads_out: true,
                    skip: &[1],
                }
            }
        }
        _ => extra_plan(rw, op, name, &ranks)?,
    };
    if plan.access.len() != operands.len() || plan.dims == 0 {
        return None;
    }
    // every buffer operand must have as many dimensions as it has subscripts
    for (i, a) in plan.access.iter().enumerate() {
        match rank_of(i) {
            Some(r) if r == a.len() => {}
            None if a.is_empty() => {}
            _ => return None,
        }
    }
    emit(rw, op, &operands, &plan)
}

struct Maker<'r, 'a, 'b> {
    rw: &'r mut Rw<'a, 'b>,
    index: TypeId,
}

impl Maker<'_, '_, '_> {
    /// An op at the end of `block` (or before `anchor` when `block` is none), and its first result.
    fn make(&mut self, at: Place, spec: OpSpec) -> ValueId {
        let made = match at {
            Place::Before(anchor) => self.rw.create_before(anchor, spec),
            Place::End(block) => self.rw.create_at_end(block, spec),
        };
        self.rw.results(made).first().copied().unwrap_or(ValueId::INVALID)
    }

    fn constant(&mut self, at: Place, n: i64) -> ValueId {
        let id = self.rw.module().intern_int(i128::from(n));
        let inner = self.rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = self.rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: self.index, span: TokenSpanIndex::INVALID });
        self.make(at, OpSpec::new("arith.constant").result(self.index).attr("value", typed))
    }
}

#[derive(Clone, Copy)]
enum Place {
    Before(OpId),
    End(BlockId),
}

/// The loop nest over `dims` iteration dimensions, before `op`: every `scf.for` is made with its body empty but for the next loop; `blocks` are the bodies,
/// outermost first, `ivs` the induction variables, `zero` the constant 0.
struct Nest {
    blocks: Vec<BlockId>,
    ivs: Vec<ValueId>,
    zero: ValueId,
    index: TypeId,
}

fn nest(rw: &mut Rw, op: OpId, operands: &[ValueId], access: &[Access], dims: usize) -> Option<Nest> {
    let index = rw.ctx().intern_type(Type::Index);
    // the number of iterations of each dimension: the size of the first buffer dimension that is subscripted by it
    let mut source: Vec<Option<(usize, usize)>> = vec![None; dims];
    for (o, a) in access.iter().enumerate() {
        for (pos, sub) in a.iter().enumerate() {
            // a dimension's size is that of the buffer dimension it alone subscripts
            if let [(d, 1)] = sub.as_slice() {
                if *d != CONSTANT && source.get(*d)?.is_none() {
                    source[*d] = Some((o, pos));
                }
            }
        }
    }
    let mut m = Maker { rw, index };
    let zero = m.constant(Place::Before(op), 0);
    let one = m.constant(Place::Before(op), 1);
    let mut bounds = Vec::new();
    for s in &source {
        let (o, pos) = (*s)?;
        let (sizes, _) = memref(m.rw, operands[o])?;
        bounds.push(match sizes.get(pos)? {
            Dim::Fixed(n) => m.constant(Place::Before(op), *n as i64),
            _ => {
                let at = m.constant(Place::Before(op), pos as i64);
                m.make(Place::Before(op), OpSpec::new("memref.dim").operands(&[operands[o], at]).result(index))
            }
        });
    }
    let mut place = Place::Before(op);
    let mut ivs = Vec::new();
    let mut blocks = Vec::new();
    for &ub in &bounds {
        let made = match place {
            Place::Before(anchor) => m.rw.create_before(anchor, OpSpec::new("scf.for").operands(&[zero, ub, one])),
            Place::End(block) => m.rw.create_at_end(block, OpSpec::new("scf.for").operands(&[zero, ub, one])),
        };
        let (_, block) = m.rw.create_region(made, &[index]);
        ivs.push(m.rw.block_args(block)[0]);
        place = Place::End(block);
        blocks.push(block);
    }
    Some(Nest { blocks, ivs, zero, index })
}

/// The subscripts of an operand: sums of the induction variables, made at `place`.
fn subs_in(m: &mut Maker, place: Place, n: &Nest, a: &Access) -> Vec<ValueId> {
    let mut out = Vec::new();
    for sub in a {
        let mut total: Option<ValueId> = None;
        for &(d, factor) in sub {
            let term = if d == CONSTANT {
                m.constant(place, factor)
            } else if factor == 1 {
                n.ivs[d]
            } else {
                let iv = n.ivs[d];
                let k = m.constant(place, factor);
                m.make(place, OpSpec::new("arith.muli").operands(&[iv, k]).result(n.index))
            };
            total = Some(match total {
                None => term,
                Some(p) => m.make(place, OpSpec::new("arith.addi").operands(&[p, term]).result(n.index)),
            });
        }
        out.push(total.unwrap_or(n.zero));
    }
    out
}

/// The terms of an affine expression of dimensions: `d0 * 2 + d1` is `[(0, 2), (1, 1)]`; `None` when it is more than that.
fn terms(store: &AffineStore, e: crate::parser::dialects::affine::AffineExprId) -> Option<Sub> {
    use crate::parser::dialects::affine::AffineBinOp;
    match store.expr(e) {
        AffineExpr::Dim(d) => Some(pure(*d as usize)),
        AffineExpr::Const(0) => Some(Vec::new()),
        AffineExpr::Const(c) => Some(vec![(CONSTANT, *c)]),
        AffineExpr::Binary { op: AffineBinOp::Add, lhs, rhs } => {
            let mut t = terms(store, *lhs)?;
            t.extend(terms(store, *rhs)?);
            Some(t)
        }
        AffineExpr::Binary { op: AffineBinOp::Mul, lhs, rhs } => match (store.expr(*lhs), store.expr(*rhs)) {
            (AffineExpr::Const(c), _) => Some(terms(store, *rhs)?.into_iter().map(|(d, f)| (d, f * c)).collect()),
            (_, AffineExpr::Const(c)) => Some(terms(store, *lhs)?.into_iter().map(|(d, f)| (d, f * c)).collect()),
            _ => None,
        },
        _ => None,
    }
}

/// [`emit_loops`], then `op` is gone.
fn emit(rw: &mut Rw, op: OpId, operands: &[ValueId], plan: &Plan) -> Option<()> {
    emit_loops(rw, op, operands, plan)?;
    rw.erase(op)
}

/// The loop nest of `plan` before `op`, which stays.
fn emit_loops(rw: &mut Rw, op: OpId, operands: &[ValueId], plan: &Plan) -> Option<()> {
    let n = nest(rw, op, operands, &plan.access, plan.dims)?;
    let body = *n.blocks.last()?;
    let mut m = Maker { rw, index: n.index };
    let count = operands.len();
    // every op writes one buffer, the last operand
    let n_in = count - 1;
    let mut loaded = Vec::new();
    for o in 0..count {
        if plan.skip.contains(&o) {
            continue;
        }
        if o < n_in || plan.reads_out {
            if let Some((_, elem)) = memref(m.rw, operands[o]) {
                let mut args = vec![operands[o]];
                args.extend(subs_in(&mut m, Place::End(body), &n, &plan.access[o]));
                loaded.push(m.make(Place::End(body), OpSpec::new("memref.load").operands(&args).result(elem)));
            } else {
                loaded.push(operands[o]);
            }
        }
    }
    let (_, elem) = memref(m.rw, operands[count - 1])?;
    let float = matches!(m.rw.ctx().get_type(elem.base()), Some(Type::Float(_)));
    let value = compute(&mut m, body, plan.body, &loaded, elem, float)?;
    let mut args = vec![value, operands[count - 1]];
    args.extend(subs_in(&mut m, Place::End(body), &n, &plan.access[count - 1]));
    m.rw.create_at_end(body, OpSpec::new("memref.store").operands(&args));
    // every loop ends in its yield, the innermost first
    for &block in n.blocks.iter().rev() {
        m.rw.create_at_end(block, OpSpec::new("scf.yield"));
    }
    Some(())
}

/// `linalg.generic`: the loop nest of its maps, with its body moved into the innermost loop.
fn lower_generic(rw: &mut Rw, op: OpId) -> Option<()> {
    if !rw.module().op(op).results.is_empty() || rw.module().op(op).regions.len() != 1 {
        return None;
    }
    let operands = operands_of(rw, op);
    let AttrValue::List(maps, _) = rw.m().attr(op, "indexing_maps")?.clone() else { return None };
    let store = rw.ctx().extension::<AffineStore>();
    let mut access: Vec<Access> = Vec::new();
    let mut dims = 0usize;
    for m in &maps {
        let AttrValue::Dialect { payload, .. } = m else { return None };
        let (kind, id) = payload.to_u32s();
        if kind != MAP_KIND {
            return None;
        }
        let map = store.map(AffineMapId::new(id as i32)).clone();
        if map.symbols != 0 {
            return None;
        }
        dims = map.dims as usize;
        access.push(map.results.iter().map(|&e| terms(&store, e)).collect::<Option<Vec<_>>>()?);
    }
    let all: Vec<usize> = (0..operands.len()).collect();
    lower_region(rw, op, &operands, access, dims, &all)
}

/// `linalg.map`: every iteration reads the inputs, the body gives the output.
fn lower_map(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let r = memref(rw, *operands.last()?)?.0.len();
    let access: Vec<Access> = vec![dims_of(&(0..r).collect::<Vec<_>>()); operands.len()];
    let n_in = operands.len() - 1;
    lower_region(rw, op, &operands, access, r, &(0..n_in).collect::<Vec<_>>())
}

/// `linalg.reduce`: the body combines an input element and the output element, along `dimensions`.
fn lower_reduce(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let removed = ints(rw, op, "dimensions")?;
    let r = memref(rw, *operands.first()?)?.0.len();
    let kept: Vec<usize> = (0..r).filter(|d| !removed.contains(d)).collect();
    let access = vec![dims_of(&(0..r).collect::<Vec<_>>()), dims_of(&kept)];
    lower_region(rw, op, &operands, access, r, &[0, 1])
}

/// The loop nest of `access`, with the body region of `op` moved into the innermost loop: its arguments are the operands `arg_from` loaded.
fn lower_region(rw: &mut Rw, op: OpId, operands: &[ValueId], access: Vec<Access>, dims: usize, arg_from: &[usize]) -> Option<()> {
    if access.len() != operands.len() || dims == 0 {
        return None;
    }
    for (i, a) in access.iter().enumerate() {
        if memref(rw, operands[i]).map(|(d, _)| d.len()) != Some(a.len()) {
            return None;
        }
    }
    let operands = operands.to_vec();
    let n = nest(rw, op, &operands, &access, dims)?;
    let body = *n.blocks.last()?;
    let anchor = rw.create_at_end(body, OpSpec::new("scf.yield"));
    let mut loaded = Vec::new();
    for &o in arg_from {
        let buffer = operands[o];
        let (_, elem) = memref(rw, buffer)?;
        let mut args = vec![buffer];
        args.extend(subs_in(&mut Maker { rw, index: n.index }, Place::Before(anchor), &n, &access[o]));
        let made = rw.create_before(anchor, OpSpec::new("memref.load").operands(&args).result(elem));
        loaded.push(rw.results(made)[0]);
    }
    let region = rw.module().op(op).regions[0];
    let block = *rw.blocks_of(region).first()?;
    let params = rw.block_args(block);
    if params.len() != loaded.len() {
        return None;
    }
    for (p, l) in params.iter().zip(&loaded) {
        rw.replace_all_uses(*p, *l);
    }
    let ops: Vec<OpId> = rw.module().block_ops(block).collect();
    let (&yield_op, inner) = ops.split_last()?;
    if rw.module().get_string(rw.module().op(yield_op).name) != "linalg.yield" {
        return None;
    }
    let results = operands_of(rw, yield_op);
    for &o in inner {
        rw.move_before(o, anchor)?;
    }
    // the values yielded are written to the outputs: the last operands, as many as are yielded
    let first_out = operands.len().checked_sub(results.len())?;
    for (j, &value) in results.iter().enumerate() {
        let o = first_out + j;
        let mut args = vec![value, operands[o]];
        args.extend(subs_in(&mut Maker { rw, index: n.index }, Place::Before(anchor), &n, &access[o]));
        rw.create_before(anchor, OpSpec::new("memref.store").operands(&args));
    }
    for &block in n.blocks.iter().rev().skip(1) {
        rw.create_at_end(block, OpSpec::new("scf.yield"));
    }
    rw.erase(yield_op)?;
    rw.erase(op)
}

fn compute(m: &mut Maker, body: BlockId, how: Body, loaded: &[ValueId], elem: TypeId, float: bool) -> Option<ValueId> {
    let end = Place::End(body);
    let ty = |spec: OpSpec| spec.result(elem);
    // the inputs are taken to the type of the output (an `i8` input of an `i32` output)
    let cast_all: Vec<ValueId>;
    let loaded = if matches!(how, Body::MulAdd | Body::QMulAdd | Body::ScaledMulAdd | Body::Mul3Add | Body::Fold(_)) {
        cast_all = loaded.iter().map(|&v| cast(m, end, v, elem)).collect();
        &cast_all[..]
    } else {
        loaded
    };
    Some(match how {
        Body::Copy => loaded[0],
        Body::ExpSub => {
            let d = m.make(end, ty(OpSpec::new("arith.subf").operands(&[loaded[0], loaded[1]])));
            m.make(end, ty(OpSpec::new("math.exp").operands(&[d])))
        }
        Body::Select => m.make(end, ty(OpSpec::new("arith.select").operands(&[loaded[0], loaded[1], loaded[2]]))),
        Body::Mul3Add => {
            let (mul, add) = if float { ("arith.mulf", "arith.addf") } else { ("arith.muli", "arith.addi") };
            let ab = m.make(end, ty(OpSpec::new(mul).operands(&[loaded[0], loaded[1]])));
            let product = m.make(end, ty(OpSpec::new(mul).operands(&[ab, loaded[2]])));
            m.make(end, ty(OpSpec::new(add).operands(&[*loaded.last()?, product])))
        }
        Body::ScaledMulAdd => {
            let (mul, add) = if float { ("arith.mulf", "arith.addf") } else { ("arith.muli", "arith.addi") };
            let a = m.make(end, ty(OpSpec::new(mul).operands(&[loaded[0], loaded[1]])));
            let b = m.make(end, ty(OpSpec::new(mul).operands(&[loaded[2], loaded[3]])));
            let product = m.make(end, ty(OpSpec::new(mul).operands(&[a, b])));
            m.make(end, ty(OpSpec::new(add).operands(&[*loaded.last()?, product])))
        }
        Body::QMulAdd => {
            let (sub, mul, add) = if float { ("arith.subf", "arith.mulf", "arith.addf") } else { ("arith.subi", "arith.muli", "arith.addi") };
            let a = m.make(end, ty(OpSpec::new(sub).operands(&[loaded[0], loaded[2]])));
            let b = m.make(end, ty(OpSpec::new(sub).operands(&[loaded[1], loaded[3]])));
            let product = m.make(end, ty(OpSpec::new(mul).operands(&[a, b])));
            m.make(end, ty(OpSpec::new(add).operands(&[*loaded.last()?, product])))
        }
        Body::MulAdd => {
            let product = m.make(end, ty(OpSpec::new(if float { "arith.mulf" } else { "arith.muli" }).operands(&[loaded[0], loaded[1]])));
            m.make(end, ty(OpSpec::new(if float { "arith.addf" } else { "arith.addi" }).operands(&[*loaded.last()?, product])))
        }
        Body::Fold(kind) => {
            let name = match (kind, float) {
                ("sum", true) => "arith.addf",
                ("sum", false) => "arith.addi",
                ("max", true) => "arith.maximumf",
                ("max", false) => "arith.maxsi",
                ("maxu", _) => "arith.maxui",
                ("minu", _) => "arith.minui",
                ("min", true) => "arith.minimumf",
                _ => "arith.minsi",
            };
            m.make(end, ty(OpSpec::new(name).operands(&[*loaded.last()?, loaded[0]])))
        }
        Body::Binary(kind) => {
            let name = match (kind, float) {
                ("add", true) => "arith.addf",
                ("add", false) => "arith.addi",
                ("sub", true) => "arith.subf",
                ("sub", false) => "arith.subi",
                ("mul", true) => "arith.mulf",
                ("mul", false) => "arith.muli",
                ("div", true) => "arith.divf",
                ("div", false) => "arith.divsi",
                ("div_unsigned", _) => "arith.divui",
                ("powf", _) => "math.powf",
                ("max_unsigned", _) => "arith.maxui",
                ("min_unsigned", _) => "arith.minui",
                ("max", true) => "arith.maximumf",
                ("max", false) => "arith.maxsi",
                ("min", true) => "arith.minimumf",
                _ => "arith.minsi",
            };
            m.make(end, ty(OpSpec::new(name).operands(&[loaded[0], loaded[1]])))
        }
        Body::Unary(kind) => {
            if !float && !matches!(kind, "abs" | "square") {
                return None;
            }
            if kind == "square" {
                return Some(m.make(end, ty(OpSpec::new(if float { "arith.mulf" } else { "arith.muli" }).operands(&[loaded[0], loaded[0]]))));
            }
            if kind == "reciprocal" {
                let real = dark_lang_common::value_store::Real::new(rug::Integer::from(1), rug::Integer::from(0), true);
                let id = m.rw.module().buf.value_store.intern_real(real);
                let inner = m.rw.ctx().intern_attr(AttrValue::Real(id, TokenSpanIndex::INVALID));
                let typed = m.rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: elem, span: TokenSpanIndex::INVALID });
                let one = m.make(end, OpSpec::new("arith.constant").result(elem).attr("value", typed));
                return Some(m.make(end, ty(OpSpec::new("arith.divf").operands(&[one, loaded[0]]))));
            }
            let name = match kind {
                "round" => "math.round",
                "rsqrt" => "math.rsqrt",
                "tanh" => "math.tanh",
                "erf" => "math.erf",
                "exp" => "math.exp",
                "log" => "math.log",
                "abs" => {
                    if float {
                        "math.absf"
                    } else {
                        "math.absi"
                    }
                }
                "negf" => "arith.negf",
                "sqrt" => "math.sqrt",
                "ceil" => "math.ceil",
                _ => "math.floor",
            };
            m.make(end, ty(OpSpec::new(name).operands(&[loaded[0]])))
        }
    })
}

/// `v` as a value of type `to`: widened, narrowed or converted between integer and float.
fn cast(m: &mut Maker, at: Place, v: ValueId, to: TypeId) -> ValueId {
    let from = m.rw.module().value(v).ty;
    if from.base() == to.base() {
        return v;
    }
    let width = |t: Option<&Type>| match t {
        Some(Type::Integer(n)) => Some((false, *n)),
        Some(Type::Float(k)) => Some((true, k.width())),
        _ => None,
    };
    let (src, dst) = (width(m.rw.ctx().get_type(from.base())), width(m.rw.ctx().get_type(to.base())));
    let name = match (src, dst) {
        (Some((false, a)), Some((false, b))) if a < b => "arith.extsi",
        (Some((false, a)), Some((false, b))) if a > b => "arith.trunci",
        (Some((true, a)), Some((true, b))) if a < b => "arith.extf",
        (Some((true, a)), Some((true, b))) if a > b => "arith.truncf",
        (Some((false, _)), Some((true, _))) => "arith.sitofp",
        (Some((true, _)), Some((false, _))) => "arith.fptosi",
        _ => return v,
    };
    m.make(at, OpSpec::new(name).operands(&[v]).result(to))
}

/// The access of every operand and the number of iteration dimensions of the `indexing_maps` of `op`.
fn maps_access(rw: &mut Rw, op: OpId) -> Option<(Vec<Access>, usize)> {
    let AttrValue::List(maps, _) = rw.m().attr(op, "indexing_maps")?.clone() else { return None };
    let store = rw.ctx().extension::<AffineStore>();
    let mut access: Vec<Access> = Vec::new();
    let mut dims = 0usize;
    for m in &maps {
        let AttrValue::Dialect { payload, .. } = m else { return None };
        let (kind, id) = payload.to_u32s();
        if kind != MAP_KIND {
            return None;
        }
        let map = store.map(AffineMapId::new(id as i32)).clone();
        if map.symbols != 0 {
            return None;
        }
        dims = map.dims as usize;
        access.push(map.results.iter().map(|&e| terms(&store, e)).collect::<Option<Vec<_>>>()?);
    }
    Some((access, dims))
}

/// `linalg.contract`: `out += a * b` over the iteration space of its `indexing_maps`. `scaled_contract` has the two scales of block-scaled
/// operands too: `out += (a * a_scale) * (b * b_scale)`.
fn lower_contract(rw: &mut Rw, op: OpId, name: &str) -> Option<()> {
    if !rw.module().op(op).results.is_empty() {
        return None;
    }
    let operands = operands_of(rw, op);
    let (access, dims) = maps_access(rw, op)?;
    if access.len() != operands.len() {
        return None;
    }
    let body = if name == "linalg.scaled_contract" { Body::ScaledMulAdd } else { Body::MulAdd };
    let plan = Plan { dims, access, body, reads_out: true, skip: &[] };
    for (i, a) in plan.access.iter().enumerate() {
        if memref(rw, operands[i]).map(|(d, _)| d.len()) != Some(a.len()) {
            return None;
        }
    }
    emit(rw, op, &operands, &plan)
}

/// What is written by layout: `(name, input, filter, output)`; a lower case spatial letter (`h w d`) of the input is `out * stride + kernel * dilation`, an upper case one
/// of the filter is that kernel dimension. `q` ops have the two zero points between the filter and the output.
const CONVS: &[(&str, &str, &str, &str)] = &[
    ("linalg.conv_1d_nwc_wcf", "nwc", "Wcf", "nwf"),
    ("linalg.conv_1d_ncw_fcw", "ncw", "fcW", "nfw"),
    ("linalg.conv_2d_nchw_fchw", "nchw", "fcHW", "nfhw"),
    ("linalg.conv_2d_nchw_fchw_q", "nchw", "fcHW", "nfhw"),
    ("linalg.conv_2d_nhwc_fhwc", "nhwc", "fHWc", "nhwf"),
    ("linalg.conv_2d_nhwc_fhwc_q", "nhwc", "fHWc", "nhwf"),
    ("linalg.conv_2d_nhwc_hwcf_q", "nhwc", "HWcf", "nhwf"),
    ("linalg.conv_2d_ngchw_fgchw", "ngchw", "fgcHW", "ngfhw"),
    ("linalg.conv_2d_ngchw_gfchw", "ngchw", "gfcHW", "ngfhw"),
    ("linalg.conv_2d_ngchw_gfchw_q", "ngchw", "gfcHW", "ngfhw"),
    ("linalg.conv_2d_nhwgc_gfhwc", "nhwgc", "gfHWc", "nhwgf"),
    ("linalg.conv_2d_nhwgc_gfhwc_q", "nhwgc", "gfHWc", "nhwgf"),
    ("linalg.conv_3d", "dhw", "DHW", "dhw"),
    ("linalg.conv_3d_ndhwc_dhwcf", "ndhwc", "DHWcf", "ndhwf"),
    ("linalg.conv_3d_ndhwc_dhwcf_q", "ndhwc", "DHWcf", "ndhwf"),
    ("linalg.conv_3d_ncdhw_fcdhw", "ncdhw", "fcDHW", "nfdhw"),
    ("linalg.depthwise_conv_1d_ncw_cw", "ncw", "cW", "ncw"),
    ("linalg.depthwise_conv_1d_nwc_wc", "nwc", "Wc", "nwc"),
    ("linalg.depthwise_conv_1d_nwc_wcm", "nwc", "Wcm", "nwcm"),
    ("linalg.depthwise_conv_2d_nchw_chw", "nchw", "cHW", "nchw"),
    ("linalg.depthwise_conv_2d_nhwc_hwc", "nhwc", "HWc", "nhwc"),
    ("linalg.depthwise_conv_2d_nhwc_hwc_q", "nhwc", "HWc", "nhwc"),
    ("linalg.depthwise_conv_2d_nhwc_hwcm", "nhwc", "HWcm", "nhwcm"),
    ("linalg.depthwise_conv_2d_nhwc_hwcm_q", "nhwc", "HWcm", "nhwcm"),
    ("linalg.depthwise_conv_3d_ncdhw_cdhw", "ncdhw", "cDHW", "ncdhw"),
    ("linalg.depthwise_conv_3d_ndhwc_dhwc", "ndhwc", "DHWc", "ndhwc"),
    ("linalg.depthwise_conv_3d_ndhwc_dhwcm", "ndhwc", "DHWcm", "ndhwcm"),
];

/// Pooling: `(name, layout of input and output, fold)`; the window is an operand of its own that gives only the size of the kernel.
const POOLS: &[(&str, &str, &str)] = &[
    ("linalg.pooling_nhwc_max_unsigned", "nhwc", "maxu"),
    ("linalg.pooling_nhwc_min_unsigned", "nhwc", "minu"),
    ("linalg.pooling_nchw_max", "nchw", "max"),
    ("linalg.pooling_nchw_sum", "nchw", "sum"),
    ("linalg.pooling_ncw_max", "ncw", "max"),
    ("linalg.pooling_ncw_sum", "ncw", "sum"),
    ("linalg.pooling_nwc_max", "nwc", "max"),
    ("linalg.pooling_nwc_min", "nwc", "min"),
    ("linalg.pooling_nwc_sum", "nwc", "sum"),
    ("linalg.pooling_nwc_max_unsigned", "nwc", "maxu"),
    ("linalg.pooling_nwc_min_unsigned", "nwc", "minu"),
    ("linalg.pooling_ndhwc_max", "ndhwc", "max"),
    ("linalg.pooling_ndhwc_min", "ndhwc", "min"),
    ("linalg.pooling_ndhwc_sum", "ndhwc", "sum"),
];

/// The ops of the plans of [`extra_plan`], for the lowered list.
pub(super) fn extra_names() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = CONVS.iter().map(|c| c.0).chain(POOLS.iter().map(|p| p.0)).collect();
    v.extend(["linalg.fill_rng_2d", "linalg.winograd_filter_transform", "linalg.winograd_input_transform", "linalg.winograd_output_transform"]);
    v.extend(["linalg.batch_matvec", "linalg.batch_vecmat", "linalg.batch_reduce_matmul", "linalg.mmt4d", "linalg.batch_mmt4d", "linalg.quantized_matmul", "linalg.quantized_batch_matmul"]);
    v
}

fn is_spatial(c: char) -> bool {
    matches!(c, 'h' | 'w' | 'd')
}

/// The plan of the ops that are written by layout, and of the matrix products with another shape.
fn extra_plan(rw: &Rw, op: OpId, name: &str, ranks: &[Option<usize>]) -> Option<Plan> {
    let strides = ints(rw, op, "strides").unwrap_or_default();
    let dilations = ints(rw, op, "dilations").unwrap_or_default();
    let pool = POOLS.iter().find(|p| p.0 == name);
    let conv = CONVS.iter().find(|c| c.0 == name);
    if conv.is_some() || pool.is_some() {
        let (input, filter, output, body, quant) = match (conv, pool) {
            (Some(&(n, i, f, o)), _) => (i, f.to_owned(), o, Body::MulAdd, n.ends_with("_q")),
            (_, Some(&(_, l, fold))) => {
                // the window is written with the kernel letters of the spatial dimensions
                (l, l.chars().filter(|&c| is_spatial(c)).map(|c| c.to_ascii_uppercase()).collect(), l, Body::Fold(fold), false)
            }
            _ => return None,
        };
        // the dimension of every letter: those of the output first, then the others
        let mut order: Vec<char> = output.chars().collect();
        for c in input.chars().chain(filter.chars()) {
            let c = if is_spatial(c) { c } else { c };
            if !order.contains(&c) {
                order.push(c);
            }
        }
        for c in filter.chars().filter(|c| c.is_ascii_uppercase()).collect::<Vec<_>>() {
            if !order.contains(&c) {
                order.push(c);
            }
        }
        let at = |c: char| order.iter().position(|&o| o == c);
        // spatial letters in the order the output has them
        let spatial: Vec<char> = output.chars().filter(|&c| is_spatial(c)).collect();
        let in_access: Access = input
            .chars()
            .map(|c| {
                if is_spatial(c) {
                    let k = spatial.iter().position(|&s| s == c)?;
                    let stride = *strides.get(k).or(strides.last()).unwrap_or(&1) as i64;
                    let dilation = *dilations.get(k).or(dilations.last()).unwrap_or(&1) as i64;
                    Some(vec![(at(c)?, stride), (at(c.to_ascii_uppercase())?, dilation)])
                } else {
                    Some(pure(at(c)?))
                }
            })
            .collect::<Option<_>>()?;
        let filter_access: Access = filter.chars().map(|c| at(c).map(pure)).collect::<Option<_>>()?;
        let out_access: Access = output.chars().map(|c| at(c).map(pure)).collect::<Option<_>>()?;
        let mut access = vec![in_access, filter_access];
        if quant {
            access.push(vec![]);
            access.push(vec![]);
        }
        access.push(out_access);
        let body = if quant { Body::QMulAdd } else { body };
        return Some(Plan { dims: order.len(), access, body, reads_out: true, skip: if pool.is_some() { &[1] } else { &[] } });
    }
    let _ = ranks;
    let plan = |dims, access: Vec<Access>, body| Plan { dims, access, body, reads_out: true, skip: &[] };
    Some(match name {
        // y[b, m] += A[b, m, k] * x[b, k]
        "linalg.batch_matvec" => plan(3, vec![dims_of(&[0, 1, 2]), dims_of(&[0, 2]), dims_of(&[0, 1])], Body::MulAdd),
        // y[b, n] += x[b, k] * B[b, k, n]
        "linalg.batch_vecmat" => plan(3, vec![dims_of(&[0, 2]), dims_of(&[0, 2, 1]), dims_of(&[0, 1])], Body::MulAdd),
        // C[m, n] += A[b, m, k] * B[b, k, n]
        "linalg.batch_reduce_matmul" => plan(4, vec![dims_of(&[0, 1, 3]), dims_of(&[0, 3, 2]), dims_of(&[1, 2])], Body::MulAdd),
        // C[m, n, m0, n0] += A[m, k, m0, k0] * B[n, k, n0, k0]  with (m, n, m0, n0, k, k0)
        "linalg.mmt4d" => plan(6, vec![dims_of(&[0, 4, 2, 5]), dims_of(&[1, 4, 3, 5]), dims_of(&[0, 1, 2, 3])], Body::MulAdd),
        "linalg.batch_mmt4d" => plan(7, vec![dims_of(&[0, 1, 5, 3, 6]), dims_of(&[0, 2, 5, 4, 6]), dims_of(&[0, 1, 2, 3, 4])], Body::MulAdd),
        // C[m, n] += (A[m, k] - a_zp) * (B[k, n] - b_zp)
        "linalg.quantized_matmul" => plan(3, vec![dims_of(&[0, 2]), dims_of(&[2, 1]), vec![], vec![], dims_of(&[0, 1])], Body::QMulAdd),
        "linalg.quantized_batch_matmul" => plan(4, vec![dims_of(&[0, 1, 3]), dims_of(&[0, 3, 2]), vec![], vec![], dims_of(&[0, 1, 2])], Body::QMulAdd),
        _ => return None,
    })
}

/// `linalg.softmax dimension(d)`: the maximum along `d` into a buffer, `exp(x - max)` into the output, its sum into another buffer, and the division.
fn lower_softmax(rw: &mut Rw, op: OpId) -> Option<()> {
    if !rw.module().op(op).results.is_empty() {
        return None;
    }
    let operands = operands_of(rw, op);
    let [input, output] = <[ValueId; 2]>::try_from(operands).ok()?;
    let (dims, elem) = memref(rw, input)?;
    let r = dims.len();
    let d = match rw.m().attr(op, "dimension")? {
        AttrValue::Int(id, _) => rw.module().integer(*id).and_then(|n| n.to_usize())?,
        AttrValue::Typed { value, .. } => match rw.ctx().get_attr(*value)? {
            AttrValue::Int(id, _) => rw.module().integer(*id).and_then(|n| n.to_usize())?,
            _ => return None,
        },
        _ => return None,
    };
    if d >= r || memref(rw, output)?.0.len() != r || !matches!(rw.ctx().get_type(elem.base()), Some(Type::Float(_))) {
        return None;
    }
    // the buffers of the maxima and the sums have the other dimensions
    let kept: Vec<usize> = (0..r).filter(|&k| k != d).collect();
    let small: smallvec::SmallVec<[Dim; 2]> = kept.iter().map(|&k| dims[k]).collect();
    if small.iter().any(|x| !matches!(x, Dim::Fixed(_))) {
        return None;
    }
    let small_ty = rw.ctx().intern_type(Type::Memref { elem, dims: small, attrs: crate::parser::ir::ids::AttrId::INVALID });
    let make_buffer = |rw: &mut Rw| {
        let made = rw.create_before(op, OpSpec::new("memref.alloca").result(small_ty));
        rw.results(made)[0]
    };
    let (max, sum) = (make_buffer(rw), make_buffer(rw));
    // the first element along `d`, for every other position (the iteration space is that of the kept dimensions)
    let first = |buffer_index: usize| -> Access {
        let _ = buffer_index;
        (0..r).map(|k| if k == d { vec![(CONSTANT, 0)] } else { pure(kept.iter().position(|&x| x == k).unwrap_or(0)) }).collect()
    };
    // the kept dimensions are the first iteration dimensions; the reduced one is the last
    let along: Access = (0..r).map(|k| pure(if k == d { r - 1 } else { kept.iter().position(|&x| x == k).unwrap_or(0) })).collect();
    let small_access: Access = dims_of(&(0..r - 1).collect::<Vec<_>>());
    let steps = [
        // max[kept] = input[kept, 0]
        (vec![input, max], Plan { dims: r - 1, access: vec![first(0), small_access.clone()], body: Body::Copy, reads_out: false, skip: &[] }),
        // max[kept] = max(max[kept], input[…])
        (vec![input, max], Plan { dims: r, access: vec![along.clone(), small_access.clone()], body: Body::Fold("max"), reads_out: true, skip: &[] }),
        // output[…] = exp(input[…] - max[kept])
        (vec![input, max, output], Plan { dims: r, access: vec![along.clone(), small_access.clone(), along.clone()], body: Body::ExpSub, reads_out: false, skip: &[] }),
        // sum[kept] = output[kept, 0] - output[kept, 0]  (zero)
        (vec![output, output, sum], Plan { dims: r - 1, access: vec![first(0), first(0), small_access.clone()], body: Body::Binary("sub"), reads_out: false, skip: &[] }),
        // sum[kept] += output[…]
        (vec![output, sum], Plan { dims: r, access: vec![along.clone(), small_access.clone()], body: Body::Fold("sum"), reads_out: true, skip: &[] }),
        // output[…] = output[…] / sum[kept]
        (vec![output, sum, output], Plan { dims: r, access: vec![along.clone(), small_access.clone(), along.clone()], body: Body::Binary("div"), reads_out: false, skip: &[] }),
    ];
    for (operands, plan) in &steps {
        emit_loops(rw, op, operands, plan)?;
    }
    rw.erase(op)
}
