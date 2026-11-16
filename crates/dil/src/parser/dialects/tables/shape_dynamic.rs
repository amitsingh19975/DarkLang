//! The `shape` ops that take apart shapes of a length known only when the program runs (a function parameter, the result of a call): `concat`, `split_at`,
//! `broadcast`, `is_broadcastable`, `cstr_broadcastable`, `shape_eq`, `cstr_eq`, `min`, `max` and `num_elements`. `shape.rs` lowers them to a fixed list of extents when
//! the length is written in the type; here the length is `tensor.dim` of the shape and the result is a `tensor.generate` of that size, or a loop over the extents for a
//! yes or no. There is no `scf.if` in this IR: where an extent may not exist (the shorter shape of a broadcast) the choice is an `scf.index_switch` on 0 or 1, so
//! the extent that is not there is never read.

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{AttrId, BlockId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::{Dim, Type},
    },
    rewrite::{OpSpec, Rewriter},
};

type Rw<'a, 'b> = Rewriter<'a, 'b>;

#[derive(Clone, Copy)]
enum At {
    Before(OpId),
    End(BlockId),
}

/// Where ops are made: before an op, or at the end of a block.
struct Cur<'r, 'a, 'b> {
    rw: &'r mut Rw<'a, 'b>,
    at: At,
    index: TypeId,
    i1: TypeId,
}

impl<'r, 'a, 'b> Cur<'r, 'a, 'b> {
    fn before(rw: &'r mut Rw<'a, 'b>, op: OpId) -> Self {
        let index = rw.ctx().intern_type(Type::Index);
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        Cur { rw, at: At::Before(op), index, i1 }
    }

    fn inside(&mut self, block: BlockId) -> Cur<'_, 'a, 'b> {
        Cur { rw: &mut *self.rw, at: At::End(block), index: self.index, i1: self.i1 }
    }

    fn new_op(&mut self, spec: OpSpec) -> OpId {
        match self.at {
            At::Before(op) => self.rw.create_before(op, spec),
            At::End(block) => self.rw.create_at_end(block, spec),
        }
    }

    fn make(&mut self, name: &'static str, args: &[ValueId], ty: TypeId) -> ValueId {
        let op = self.new_op(OpSpec::new(name).operands(args).result(ty));
        self.rw.results(op)[0]
    }

    fn constant(&mut self, n: i128, ty: TypeId) -> ValueId {
        let id = self.rw.module().intern_int(n);
        let inner = self.rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = self.rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
        let op = self.new_op(OpSpec::new("arith.constant").result(ty).attr("value", typed));
        self.rw.results(op)[0]
    }

    fn idx(&mut self, n: i128) -> ValueId {
        let ty = self.index;
        self.constant(n, ty)
    }

    fn yes(&mut self) -> ValueId {
        let ty = self.i1;
        self.constant(1, ty)
    }

    fn cmp(&mut self, pred: &str, a: ValueId, b: ValueId) -> ValueId {
        let text = self.rw.module().intern_string(pred);
        let p = self.rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
        let ty = self.i1;
        let op = self.new_op(OpSpec::new("arith.cmpi").operands(&[a, b]).result(ty).attr("predicate", p));
        self.rw.results(op)[0]
    }

    fn arith(&mut self, name: &'static str, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.index;
        self.make(name, &[a, b], ty)
    }

    fn logic(&mut self, name: &'static str, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.i1;
        self.make(name, &[a, b], ty)
    }

    fn select(&mut self, cond: ValueId, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.index;
        self.make("arith.select", &[cond, a, b], ty)
    }

    fn extract(&mut self, shape: ValueId, at: ValueId) -> ValueId {
        let ty = self.index;
        self.make("tensor.extract", &[shape, at], ty)
    }

    /// The length of a shape.
    fn len(&mut self, shape: ValueId) -> ValueId {
        let zero = self.idx(0);
        let ty = self.index;
        self.make("tensor.dim", &[shape, zero], ty)
    }

    /// `cond ? then : otherwise`, where only the branch taken runs: an `scf.index_switch` on 1 (the case) or 0 (the default).
    fn choose(
        &mut self,
        cond: ValueId,
        then: impl FnOnce(&mut Cur<'_, 'a, 'b>) -> ValueId,
        otherwise: impl FnOnce(&mut Cur<'_, 'a, 'b>) -> ValueId,
    ) -> ValueId {
        let (one, zero) = (self.idx(1), self.idx(0));
        let selector = self.select(cond, one, zero);
        let case = self.rw.module().intern_int(1);
        let cases = self.rw.ctx().intern_attr(AttrValue::List(vec![AttrValue::Int(case, TokenSpanIndex::INVALID)], TokenSpanIndex::INVALID));
        let ty = self.index;
        let switch = self.new_op(OpSpec::new("scf.index_switch").operand(selector).attr("cases", cases).result(ty));
        let (_, block) = self.rw.create_region(switch, &[]);
        let mut inner = self.inside(block);
        let value = then(&mut inner);
        inner.new_op(OpSpec::new("scf.yield").operand(value));
        let (_, block) = self.rw.create_region(switch, &[]);
        let mut inner = self.inside(block);
        let value = otherwise(&mut inner);
        inner.new_op(OpSpec::new("scf.yield").operand(value));
        self.rw.results(switch)[0]
    }

    /// A `tensor<?xindex>` of `size` extents, element `i` being `body(i)`.
    fn generate(&mut self, size: ValueId, body: impl FnOnce(&mut Cur<'_, 'a, 'b>, ValueId) -> ValueId) -> ValueId {
        let ty = extents_type(self.rw);
        let made = self.new_op(OpSpec::new("tensor.generate").operand(size).result(ty));
        let index = self.index;
        let (_, block) = self.rw.create_region(made, &[index]);
        let i = self.rw.block_args(block)[0];
        let mut inner = self.inside(block);
        let value = body(&mut inner, i);
        inner.new_op(OpSpec::new("tensor.yield").operand(value));
        self.rw.results(made)[0]
    }

    /// `acc = body(i, acc)` for `i` in `0..end`, from `init`, as an `scf.for` that carries one value of `ty`.
    fn fold(&mut self, end: ValueId, init: ValueId, ty: TypeId, body: impl FnOnce(&mut Cur<'_, 'a, 'b>, ValueId, ValueId) -> ValueId) -> ValueId {
        let (zero, one) = (self.idx(0), self.idx(1));
        let looped = self.new_op(OpSpec::new("scf.for").operands(&[zero, end, one, init]).result(ty));
        let index = self.index;
        let (_, block) = self.rw.create_region(looped, &[index, ty]);
        let args = self.rw.block_args(block).to_vec();
        let mut inner = self.inside(block);
        let value = body(&mut inner, args[0], args[1]);
        inner.new_op(OpSpec::new("scf.yield").operand(value));
        self.rw.results(looped)[0]
    }
}

fn extents_type(rw: &Rw) -> TypeId {
    let index = rw.ctx().intern_type(Type::Index);
    rw.ctx().intern_type(Type::Tensor { elem: index, dims: smallvec::smallvec![Dim::Dynamic], attrs: AttrId::INVALID })
}

/// The result of `op`, a shape made as `made` (a `tensor<?xindex>`), as the type the op is written with.
fn finish(rw: &mut Rw, op: OpId, made: ValueId) -> Option<()> {
    let want = rw.module().value(*rw.results(op).first()?).ty;
    if rw.module().value(made).ty == want {
        return rw.replace(op, &[made]);
    }
    rw.replace_with(op, OpSpec::new("tensor.cast").operand(made).result(want))
}

fn operands_of(rw: &Rw, op: OpId) -> Vec<ValueId> {
    rw.module().op(op).operands.iter().map(|u| u.value).collect()
}

/// `a` followed by `b`.
pub(super) fn concat(rw: &mut Rw, op: OpId) -> Option<()> {
    let [a, b] = rw.operands::<2>(op)?;
    let mut c = Cur::before(rw, op);
    let (la, lb) = (c.len(a), c.len(b));
    let n = c.arith("arith.addi", la, lb);
    let made = c.generate(n, |c, i| {
        let in_a = c.cmp("ult", i, la);
        c.choose(
            in_a,
            |c| c.extract(a, i),
            |c| {
                let j = c.arith("arith.subi", i, la);
                c.extract(b, j)
            },
        )
    });
    finish(rw, op, made)
}

/// The first `at` extents and the rest (a negative `at` counts from the end).
pub(super) fn split_at(rw: &mut Rw, op: OpId) -> Option<()> {
    let [shape, at] = rw.operands::<2>(op)?;
    let results = rw.results(op);
    if results.len() != 2 {
        return None;
    }
    let mut c = Cur::before(rw, op);
    let n = c.len(shape);
    let zero = c.idx(0);
    let negative = c.cmp("slt", at, zero);
    let from_end = c.arith("arith.addi", n, at);
    let k = c.select(negative, from_end, at);
    let head = c.generate(k, |c, i| c.extract(shape, i));
    let rest = c.arith("arith.subi", n, k);
    let tail = c.generate(rest, |c, i| {
        let j = c.arith("arith.addi", i, k);
        c.extract(shape, j)
    });
    let mut made = Vec::new();
    for (part, want) in [(head, results[0]), (tail, results[1])] {
        let want = rw.module().value(want).ty;
        if rw.module().value(part).ty == want {
            made.push(part);
        } else {
            let cast = rw.create_before(op, OpSpec::new("tensor.cast").operand(part).result(want));
            made.push(rw.results(cast)[0]);
        }
    }
    rw.replace(op, &made)
}

/// The extent of `shape` at position `i` of a broadcast that is `rank` long (the shapes are aligned at the end), 1 where the shape is too short to have one.
fn extent_at(c: &mut Cur<'_, '_, '_>, shape: ValueId, i: ValueId, rank: ValueId) -> ValueId {
    let len = c.len(shape);
    let start = c.arith("arith.subi", rank, len);
    let present = c.cmp("uge", i, start);
    c.choose(
        present,
        |c| {
            let j = c.arith("arith.subi", i, start);
            c.extract(shape, j)
        },
        |c| c.idx(1),
    )
}

fn longest(c: &mut Cur<'_, '_, '_>, shapes: &[ValueId]) -> ValueId {
    let mut rank = c.len(shapes[0]);
    for &s in &shapes[1..] {
        let l = c.len(s);
        rank = c.arith("arith.maxui", rank, l);
    }
    rank
}

/// The extent a broadcast has at `i`: the first that is not 1.
fn broadcast_extent(c: &mut Cur<'_, '_, '_>, shapes: &[ValueId], i: ValueId, rank: ValueId) -> ValueId {
    let one = c.idx(1);
    let mut value = extent_at(c, shapes[0], i, rank);
    for &s in &shapes[1..] {
        let e = extent_at(c, s, i, rank);
        let is_one = c.cmp("eq", value, one);
        value = c.select(is_one, e, value);
    }
    value
}

pub(super) fn broadcast(rw: &mut Rw, op: OpId) -> Option<()> {
    let shapes = operands_of(rw, op);
    if shapes.is_empty() {
        return None;
    }
    let mut c = Cur::before(rw, op);
    let rank = longest(&mut c, &shapes);
    let made = c.generate(rank, |c, i| broadcast_extent(c, &shapes, i, rank));
    finish(rw, op, made)
}

/// Whether the shapes broadcast: at each position the extents that are not 1 are equal.
pub(super) fn is_broadcastable(rw: &mut Rw, op: OpId) -> Option<()> {
    let shapes = operands_of(rw, op);
    if shapes.is_empty() {
        return None;
    }
    let mut c = Cur::before(rw, op);
    let rank = longest(&mut c, &shapes);
    let yes = c.yes();
    let ty = c.i1;
    let ok = c.fold(rank, yes, ty, |c, i, acc| {
        let one = c.idx(1);
        let value = broadcast_extent(c, &shapes, i, rank);
        let mut all = acc;
        for &s in &shapes {
            let e = extent_at(c, s, i, rank);
            let is_one = c.cmp("eq", e, one);
            let same = c.cmp("eq", e, value);
            let fine = c.logic("arith.ori", is_one, same);
            all = c.logic("arith.andi", all, fine);
        }
        all
    });
    rw.replace(op, &[ok])
}

/// Whether the shapes are of one length and extent by extent the same.
pub(super) fn equal(rw: &mut Rw, op: OpId) -> Option<()> {
    let shapes = operands_of(rw, op);
    let mut c = Cur::before(rw, op);
    let mut ok = c.yes();
    for pair in shapes.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let (la, lb) = (c.len(a), c.len(b));
        let same_len = c.cmp("eq", la, lb);
        // the loop runs over the extents only when the lengths agree, so neither shape is read past its end
        let zero = c.idx(0);
        let bound = c.select(same_len, la, zero);
        let yes = c.yes();
        let ty = c.i1;
        let agree = c.fold(bound, yes, ty, |c, i, acc| {
            let (x, y) = (c.extract(a, i), c.extract(b, i));
            let eq = c.cmp("eq", x, y);
            c.logic("arith.andi", acc, eq)
        });
        let both = c.logic("arith.andi", same_len, agree);
        ok = c.logic("arith.andi", ok, both);
    }
    rw.replace(op, &[ok])
}

/// The smaller or the larger extent at each position (the shapes have the length of the first).
pub(super) fn extremum(rw: &mut Rw, op: OpId, name: &'static str) -> Option<()> {
    let [a, b] = rw.operands::<2>(op)?;
    let mut c = Cur::before(rw, op);
    let n = c.len(a);
    let made = c.generate(n, |c, i| {
        let (x, y) = (c.extract(a, i), c.extract(b, i));
        c.arith(name, x, y)
    });
    finish(rw, op, made)
}

/// The product of the extents.
pub(super) fn num_elements(rw: &mut Rw, op: OpId) -> Option<()> {
    let [shape] = rw.operands::<1>(op)?;
    let mut c = Cur::before(rw, op);
    let n = c.len(shape);
    let one = c.idx(1);
    let ty = c.index;
    let product = c.fold(n, one, ty, |c, i, acc| {
        let e = c.extract(shape, i);
        c.arith("arith.muli", acc, e)
    });
    rw.replace(op, &[product])
}
