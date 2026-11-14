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
type Access = Vec<usize>;

/// What the body computes from the values loaded (`ins`, then the `outs` as they were), for the values stored (`outs`).
#[derive(Clone, Copy)]
enum Body {
    /// The first value.
    Copy,
    Binary(&'static str),
    Unary(&'static str),
    /// `out + a * b`
    MulAdd,
}

struct Plan {
    dims: usize,
    /// One access per operand (`ins` then `outs`); a scalar has none.
    access: Vec<Access>,
    body: Body,
    /// Whether the outputs are read (a reduction).
    reads_out: bool,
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
    ] {
        set.on(name).named("linalg-to-loops").run(move |rw, op| lower(rw, op, name));
    }
    set.on("linalg.broadcast").named("linalg-to-loops").run(|rw, op| lower(rw, op, "linalg.broadcast"));
    set.on("linalg.generic").named("linalg-generic-to-loops").run(lower_generic);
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
    let identity = |n: usize| (0..n).collect::<Vec<_>>();
    let plan = match name {
        "linalg.fill" => {
            let r = rank_of(1)?;
            Plan { dims: r, access: vec![vec![], identity(r)], body: Body::Copy, reads_out: false }
        }
        "linalg.copy" => {
            let r = rank_of(1)?;
            Plan { dims: r, access: vec![identity(r), identity(r)], body: Body::Copy, reads_out: false }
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
            Plan { dims: r, access, body, reads_out: false }
        }
        // C[m, n] += A[m, k] * B[k, n]  with the iteration space (m, n, k)
        "linalg.matmul" => Plan { dims: 3, access: vec![vec![0, 2], vec![2, 1], vec![0, 1]], body: Body::MulAdd, reads_out: true },
        // y[m] += A[m, k] * x[k]
        "linalg.matvec" => Plan { dims: 2, access: vec![vec![0, 1], vec![1], vec![0]], body: Body::MulAdd, reads_out: true },
        // y[n] += x[k] * B[k, n]
        "linalg.vecmat" => Plan { dims: 2, access: vec![vec![1], vec![1, 0], vec![0]], body: Body::MulAdd, reads_out: true },
        // c[] += a[k] * b[k]
        "linalg.dot" => Plan { dims: 1, access: vec![vec![0], vec![0], vec![]], body: Body::MulAdd, reads_out: true },
        // C[b, m, n] += A[b, m, k] * B[b, k, n]  with (b, m, n, k)
        "linalg.batch_matmul" => Plan {
            dims: 4,
            access: vec![vec![0, 1, 3], vec![0, 3, 2], vec![0, 1, 2]],
            body: Body::MulAdd,
            reads_out: true,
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
            Plan { dims: r, access: vec![input, identity(r)], body: Body::Copy, reads_out: false }
        }
        // out[…] = in[the output's dimensions that are not in `dimensions`]
        "linalg.broadcast" => {
            let added = ints(rw, op, "dimensions")?;
            let r = rank_of(1)?;
            let kept: Vec<usize> = (0..r).filter(|d| !added.contains(d)).collect();
            Plan { dims: r, access: vec![kept, identity(r)], body: Body::Copy, reads_out: false }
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

/// A subscript that is the constant 0 (a broadcast dimension, `affine_map<(d0) -> (0)>`).
const ZERO: usize = usize::MAX;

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
        for (pos, &d) in a.iter().enumerate() {
            if d != ZERO && source.get(d)?.is_none() {
                source[d] = Some((o, pos));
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

fn subscripts(n: &Nest, a: &Access) -> Vec<ValueId> {
    a.iter().map(|&d| if d == ZERO { n.zero } else { n.ivs[d] }).collect()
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
        if o < n_in || plan.reads_out {
            if let Some((_, elem)) = memref(m.rw, operands[o]) {
                let mut args = vec![operands[o]];
                args.extend(subscripts(&n, &plan.access[o]));
                loaded.push(m.make(Place::End(body), OpSpec::new("memref.load").operands(&args).result(elem)));
            } else {
                loaded.push(operands[o]);
            }
        }
    }
    let (_, elem) = memref(m.rw, operands[count - 1])?;
    let float = matches!(m.rw.ctx().get_type(elem.base()), Some(Type::Float(_)));
    let value = compute(&mut m, body, plan.body, &loaded, elem, float, n_in)?;
    let mut args = vec![value, operands[count - 1]];
    args.extend(subscripts(&n, &plan.access[count - 1]));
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
        access.push(
            map.results
                .iter()
                .map(|&e| match store.expr(e) {
                    AffineExpr::Dim(d) => Some(*d as usize),
                    AffineExpr::Const(0) => Some(ZERO),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?,
        );
    }
    if access.len() != operands.len() || dims == 0 {
        return None;
    }
    for (i, a) in access.iter().enumerate() {
        if memref(rw, operands[i]).map(|(d, _)| d.len()) != Some(a.len()) {
            return None;
        }
    }
    let n = nest(rw, op, &operands, &access, dims)?;
    let body = *n.blocks.last()?;
    let anchor = rw.create_at_end(body, OpSpec::new("scf.yield"));
    let mut loaded = Vec::new();
    for (o, &buffer) in operands.iter().enumerate() {
        let (_, elem) = memref(rw, buffer)?;
        let mut args = vec![buffer];
        args.extend(subscripts(&n, &access[o]));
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
        args.extend(subscripts(&n, &access[o]));
        rw.create_before(anchor, OpSpec::new("memref.store").operands(&args));
    }
    for &block in n.blocks.iter().rev().skip(1) {
        rw.create_at_end(block, OpSpec::new("scf.yield"));
    }
    rw.erase(yield_op)?;
    rw.erase(op)
}

fn compute(m: &mut Maker, body: BlockId, how: Body, loaded: &[ValueId], elem: TypeId, float: bool, n_in: usize) -> Option<ValueId> {
    let end = Place::End(body);
    let ty = |spec: OpSpec| spec.result(elem);
    Some(match how {
        Body::Copy => loaded[0],
        Body::MulAdd => {
            let product = m.make(end, ty(OpSpec::new(if float { "arith.mulf" } else { "arith.muli" }).operands(&[loaded[0], loaded[1]])));
            m.make(end, ty(OpSpec::new(if float { "arith.addf" } else { "arith.addi" }).operands(&[loaded[n_in], product])))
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
