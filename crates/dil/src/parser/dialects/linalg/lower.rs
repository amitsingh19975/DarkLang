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
    ] {
        set.on(name).named("linalg-to-loops").run(move |rw, op| lower(rw, op, name));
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
                    AttrValue::Int(id, _) => rw.module().integer(*id).and_then(|n| n.to_usize()).map(|n| vec![n; 2]),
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
                ("add" | "sub" | "mul" | "div" | "max" | "min", 2) => Body::Binary(match kind.as_str() {
                    "add" => "add",
                    "sub" => "sub",
                    "mul" => "mul",
                    "div" => "div",
                    "max" => "max",
                    _ => "min",
                }),
                ("exp" | "log" | "abs" | "negf" | "sqrt" | "ceil" | "floor", 1) => Body::Unary(match kind.as_str() {
                    "exp" => "exp",
                    "log" => "log",
                    "abs" => "abs",
                    "negf" => "negf",
                    "sqrt" => "sqrt",
                    "ceil" => "ceil",
                    _ => "floor",
                }),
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
        _ => return None,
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

fn emit(rw: &mut Rw, op: OpId, operands: &[ValueId], plan: &Plan) -> Option<()> {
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
    m.rw.erase(op)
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
    Some(match how {
        Body::Copy => loaded[0],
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
                ("max", true) => "arith.maximumf",
                ("max", false) => "arith.maxsi",
                ("min", true) => "arith.minimumf",
                _ => "arith.minsi",
            };
            m.make(end, ty(OpSpec::new(name).operands(&[loaded[0], loaded[1]])))
        }
        Body::Unary(kind) => {
            if !float && kind != "abs" {
                return None;
            }
            let name = match kind {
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
