//! Values that have parts, and what memory holds.
//!
//! A variable (a local, or what an `inout` or borrowed parameter refers to) is a set of **leaves**: the scalars and slice
//! descriptors at its byte offsets. A leaf nothing has written is one unknown per variable, **era**, offset and type, so reading
//! it twice gives the same value; forgetting a variable (a loop or a call may have written it) moves it to a new era.
//!
//! The elements of a slice are not followed: a read is any value, and a write changes nothing that is followed. That is sound
//! because no address of a variable gets into a slice without the variable being given up on ([`Run::escaped`]).

use std::collections::BTreeMap;
use std::rc::Rc;

use ahash::{AHashMap, AHashSet};

use super::{attr, exclusive, Failure, Run, Term};
use crate::parser::dialects::llvm::vm::{gep_offset, raw_indices};
use crate::parser::ir::{
    attr::AttrValue,
    ids::{BlockId, OpId, TypeId, ValueId},
    layout::field_offsets,
    types::{Dim, Type},
    value::ValueDef,
    walk::ops_under,
};
use crate::vm::memory::size_of;

/// An array longer than this is not split into its elements.
const MAX_PARTS: u64 = 64;

#[derive(Clone)]
pub(super) struct Leaf {
    pub(super) ty: TypeId,
    size: u64,
    pub(super) term: Term,
}

#[derive(Clone, Default)]
pub(super) struct Var {
    era: u32,
    pub(super) leaves: BTreeMap<u64, Leaf>,
}

pub(super) type Memory = AHashMap<ValueId, Var>;

/// What [`Run::trace`] finds: the values an address leads back to, or that it could be anything.
#[derive(Default)]
struct Targets {
    values: AHashSet<ValueId>,
    anywhere: bool,
}

/// The parameters an inlined function writes through and hands back, by position.
#[derive(Default)]
pub(super) struct Summary {
    writes: Vec<usize>,
    returns: Vec<usize>,
    anywhere: bool,
}

/// A leaf of a variable: where it is, and its type.
#[derive(Clone, Copy)]
pub(super) struct Cell {
    pub(super) slot: ValueId,
    pub(super) offset: u64,
    pub(super) ty: TypeId,
}

impl<'a> Run<'a> {
    pub(super) fn size(&self, ty: TypeId) -> Option<u64> {
        size_of(self.module, self.ctx, ty).ok().map(|n| n as u64)
    }

    /// The fields of a struct or the elements of a short array, each at its byte offset.
    pub(super) fn parts(&self, ty: TypeId) -> Option<Vec<(u64, TypeId)>> {
        match self.ctx.get_type(ty.base())? {
            Type::Struct { fields, .. } => {
                let offsets = field_offsets(self.module, self.ctx, ty)?;
                Some(offsets.into_iter().zip(fields.iter().map(|f| f.ty)).collect())
            }
            Type::Array { elem, len } => {
                let (len, stride) = (len.value()?, self.size(*elem)?);
                (len <= MAX_PARTS).then(|| (0..len).map(|i| (i * stride, *elem)).collect())
            }
            _ => None,
        }
    }

    /// The element of a `memref` of one dimension: its length where the type says it, and its size.
    fn sequence(&self, ty: TypeId) -> Option<(Option<u64>, u64)> {
        match self.ctx.get_type(ty.base())? {
            Type::Memref { elem, dims, .. } if dims.len() == 1 => {
                let len = match &dims[0] {
                    Dim::Dynamic => None,
                    fixed => Some(fixed.value()?),
                };
                Some((len, self.size(*elem)?))
            }
            _ => None,
        }
    }

    fn declare(&mut self, sort: &str) -> String {
        self.names += 1;
        let name = format!("v{}", self.names);
        self.script.push_str(&format!("(declare-const {name} {sort})\n"));
        name
    }

    fn literal(&self, n: u64) -> String {
        format!("(_ bv{n} {})", self.module.target.pointer_width())
    }

    /// An arbitrary value of the type `ty`.
    pub(super) fn arbitrary_of(&mut self, ty: TypeId) -> Term {
        let width = match self.ctx.get_type(ty.base()) {
            Some(Type::Integer(w)) => Some(*w),
            Some(Type::Index { .. }) => Some(self.module.target.pointer_width()),
            _ => None,
        };
        match width {
            Some(1) => return Term::Bool(self.declare("Bool")),
            Some(w) => return Term::Bits(self.declare(&format!("(_ BitVec {w})")), w),
            None => {}
        }
        if let Some(parts) = self.parts(ty) {
            return Term::Record(parts.into_iter().map(|(_, ty)| self.arbitrary_of(ty)).collect());
        }
        match self.sequence(ty) {
            Some((len, stride)) => {
                let len = match len {
                    Some(n) => self.literal(n),
                    None => self.declare(&format!("(_ BitVec {})", self.module.target.pointer_width())),
                };
                Term::View { len, stride }
            }
            None => Term::Opaque,
        }
    }

    /// The names a counterexample shows for the value a parameter, or a part of it, holds on entry.
    pub(super) fn name_value(&mut self, name: &str, ty: TypeId, term: &Term) {
        match term {
            Term::Bool(_) | Term::Bits(..) => self.params.push((name.to_owned(), term.clone())),
            Term::View { len, .. } if len.starts_with('v') => {
                let width = self.module.target.pointer_width();
                self.params.push((format!("{name}.len()"), Term::Bits(len.clone(), width)));
            }
            Term::Record(items) => {
                let names: Vec<(String, TypeId)> = match self.ctx.get_type(ty.base()) {
                    Some(Type::Struct { fields, .. }) => fields.iter().map(|f| (format!("{name}.{}", self.module.get_string(f.name)), f.ty)).collect(),
                    Some(Type::Array { elem, .. }) => (0..items.len()).map(|i| (format!("{name}[{i}]"), *elem)).collect(),
                    _ => return,
                };
                for ((name, ty), item) in names.into_iter().zip(items) {
                    self.name_value(&name, ty, item);
                }
            }
            _ => {}
        }
    }

    /// What the scalar `cell` holds.
    pub(super) fn leaf(&mut self, memory: &mut Memory, cell: Cell) -> Term {
        let Cell { slot, offset, ty } = cell;
        let size = self.size(ty);
        let (Some(size), false) = (size, self.escaped.contains(&slot)) else { return self.arbitrary_of(ty) };
        let var = memory.entry(slot).or_default();
        if let Some(held) = var.leaves.get(&offset)
            && held.ty.base() == ty.base()
        {
            return held.term.clone();
        }
        // (read as another type than it was written as)
        if var.leaves.iter().any(|(&at, held)| at < offset + size && offset < at + held.size) {
            return self.arbitrary_of(ty);
        }
        let era = var.era;
        let term = match self.initial.get(&(slot, era, offset, ty.base())) {
            Some(term) => term.clone(),
            None => {
                let term = self.arbitrary_of(ty);
                if era == 0
                    && let Some(name) = self.param_names.get(&slot).cloned()
                {
                    let name = if offset == 0 { name } else { format!("{name} (byte {offset})") };
                    self.name_value(&name, ty, &term);
                }
                self.initial.insert((slot, era, offset, ty.base()), term.clone());
                term
            }
        };
        memory.entry(slot).or_default().leaves.insert(offset, Leaf { ty, size, term: term.clone() });
        term
    }

    pub(super) fn read(&mut self, memory: &mut Memory, cell: Cell) -> Term {
        match self.parts(cell.ty) {
            Some(parts) => Term::Record(parts.into_iter().map(|(at, ty)| self.read(memory, Cell { offset: cell.offset + at, ty, ..cell })).collect()),
            None => self.leaf(memory, cell),
        }
    }

    pub(super) fn write(&mut self, memory: &mut Memory, cell: Cell, term: Term) {
        let Cell { slot, offset, ty } = cell;
        if let Some(parts) = self.parts(ty) {
            let mut items = match term {
                Term::Record(items) => items,
                _ => Vec::new(),
            }
            .into_iter();
            for (at, ty) in parts {
                let item = items.next().unwrap_or(Term::Opaque);
                self.write(memory, Cell { slot, offset: offset + at, ty }, item);
            }
            return;
        }
        let Some(size) = self.size(ty) else { return self.forget(slot, memory) };
        let term = if term == Term::Opaque { self.arbitrary_of(ty) } else { term };
        let var = memory.entry(slot).or_default();
        let overlapped: Vec<u64> = var.leaves.iter().filter(|&(&at, held)| at < offset + size && offset < at + held.size).map(|(&at, _)| at).collect();
        let mut partly = false;
        for at in overlapped {
            if let Some(held) = var.leaves.remove(&at) {
                partly |= at < offset || at + held.size > offset + size;
            }
        }
        // (what is left of a value that was partly written is not what it was)
        if partly {
            self.eras += 1;
            var.era = self.eras;
        }
        var.leaves.insert(offset, Leaf { ty, size, term });
    }

    /// What `slot` holds is anything from here on.
    pub(super) fn forget(&mut self, slot: ValueId, memory: &mut Memory) {
        self.eras += 1;
        memory.insert(slot, Var { era: self.eras, leaves: BTreeMap::new() });
    }

    /// Memory where `when` holds is `a`'s, else `b`'s.
    pub(super) fn join_memory(&mut self, when: &str, a: &Memory, mut b: Memory) -> Memory {
        let slots: AHashSet<ValueId> = a.keys().chain(b.keys()).copied().collect();
        let mut joined = Memory::new();
        for slot in slots {
            let left = a.get(&slot).cloned().unwrap_or_default();
            let right = b.remove(&slot).unwrap_or_default();
            let mut cells: BTreeMap<u64, (TypeId, u64)> = BTreeMap::new();
            let mut clashed = false;
            for (&offset, leaf) in left.leaves.iter().chain(&right.leaves) {
                let clash = cells.iter().any(|(&at, &(ty, size))| at < offset + leaf.size && offset < at + size && (at != offset || ty.base() != leaf.ty.base()));
                if clash {
                    clashed = true;
                } else {
                    cells.insert(offset, (leaf.ty, leaf.size));
                }
            }
            let era = if left.era == right.era && !clashed {
                left.era
            } else {
                self.eras += 1;
                self.eras
            };
            let mut var = Var { era, leaves: BTreeMap::new() };
            let mut sides: [Memory; 2] = [[(slot, left)].into_iter().collect(), [(slot, right)].into_iter().collect()];
            for (offset, (ty, size)) in cells {
                let cell = Cell { slot, offset, ty };
                let x = self.leaf(&mut sides[0], cell);
                let y = self.leaf(&mut sides[1], cell);
                var.leaves.insert(offset, Leaf { ty, size, term: self.choose(when, x, y) });
            }
            joined.insert(slot, var);
        }
        joined
    }

    /// The bytes the variable `slot` has.
    fn extent(&self, slot: ValueId) -> Option<u64> {
        self.extents.get(&slot).copied()
    }

    /// The callee of `call`, where it is run as part of this function.
    pub(super) fn inlined(&self, call: OpId) -> Option<OpId> {
        let Some(AttrValue::SymbolRef(path, _)) = attr(self.module, self.ctx, call, "callee") else { return None };
        let callee = self.symbols.resolve_from(self.module, call, path)?;
        let inline = ["alwaysinline", "inlinehint"].iter().any(|k| attr(self.module, self.ctx, callee, k).is_some());
        (inline && !self.module.op(callee).regions.is_empty()).then_some(callee)
    }

    /// Where an address computed from `value` may lead: `known` says it of the values it has an answer for, and the rest follow
    /// from what they are computed from. An address read out of memory leads into no variable: none is ever kept there.
    fn trace(&mut self, value: ValueId, known: &dyn Fn(&Self, ValueId) -> Option<Vec<ValueId>>, seen: &mut AHashSet<ValueId>, into: &mut Targets) {
        let address = matches!(self.ctx.get_type(self.module.value(value).ty.base()), Some(Type::Ptr | Type::Memref { .. }));
        if !address || !seen.insert(value) {
            return;
        }
        if let Some(found) = known(self, value) {
            into.values.extend(found);
            return;
        }
        let ValueDef::OpResult { op } = self.module.value(value).def else {
            into.anywhere = true;
            return;
        };
        let operands: Vec<ValueId> = match self.op_name(op) {
            "llvm.load" | "memref.load" | "llvm.alloca" | "memref.alloca" => Vec::new(),
            "func.call" => match self.inlined(op) {
                Some(callee) => {
                    let summary = self.summary(callee);
                    into.anywhere |= summary.anywhere;
                    summary.returns.iter().filter_map(|&i| self.module.op(op).operands.get(i)).map(|u| u.value).collect()
                }
                // (a callee lent a variable gives no reference back: see `call`)
                None => Vec::new(),
            },
            _ => std::iter::once(op).chain(ops_under(self.module, op)).flat_map(|o| self.module.op(o).operands.iter().map(|u| u.value)).collect(),
        };
        for operand in operands {
            self.trace(operand, known, seen, into);
        }
    }

    /// The addresses `op` writes to itself: what it stores to, makes a slice of, or lends to write.
    fn targets(&mut self, op: OpId) -> (Vec<ValueId>, bool) {
        let operands: Vec<ValueId> = self.module.op(op).operands.iter().map(|u| u.value).collect();
        let targets = match self.op_name(op) {
            "memref.store" | "llvm.store" => operands.get(1).copied().into_iter().collect(),
            "memref.from_ptr" => operands.first().copied().into_iter().collect(),
            "func.call" => match self.inlined(op) {
                Some(callee) => {
                    let summary = self.summary(callee);
                    return (summary.writes.iter().filter_map(|&i| operands.get(i).copied()).collect(), summary.anywhere);
                }
                None => {
                    let callee = match attr(self.module, self.ctx, op, "callee") {
                        Some(AttrValue::SymbolRef(path, _)) => self.symbols.resolve_from(self.module, op, path),
                        _ => None,
                    };
                    let lent = |index| callee.is_none_or(|c| exclusive(self.module, self.ctx, c, index) || self.behind(c, index).is_none());
                    operands.iter().enumerate().filter(|&(i, _)| lent(i)).map(|(_, &v)| v).collect()
                }
            },
            _ => Vec::new(),
        };
        (targets, false)
    }

    /// Which parameters an inlined function writes through, and which its result may lead into.
    fn summary(&mut self, function: OpId) -> Rc<Summary> {
        if let Some(known) = self.summaries.get(&function) {
            return known.clone();
        }
        // (until it is worked out: a function that leads back to itself may write anything)
        self.summaries.insert(function, Rc::new(Summary { anywhere: true, ..Summary::default() }));
        let module = self.module;
        let params: Vec<ValueId> = module
            .op(function)
            .regions
            .first()
            .and_then(|&r| module.region(r).blocks.first())
            .map(|&b| module.block(b).args.to_vec())
            .unwrap_or_default();
        let known = |_: &Self, v: ValueId| params.contains(&v).then(|| vec![v]);
        let (mut written, mut returned) = (Targets::default(), Targets::default());
        let mut seen = [AHashSet::new(), AHashSet::new()];
        for op in ops_under(module, function) {
            let (targets, anywhere) = self.targets(op);
            written.anywhere |= anywhere;
            for target in targets {
                self.trace(target, &known, &mut seen[0], &mut written);
            }
            if self.op_name(op) == "func.return" {
                for operand in &module.op(op).operands {
                    self.trace(operand.value, &known, &mut seen[1], &mut returned);
                }
            }
        }
        let indices = |values: &AHashSet<ValueId>| (0..params.len()).filter(|&i| values.contains(&params[i])).collect();
        let summary = Rc::new(Summary { writes: indices(&written.values), returns: indices(&returned.values), anywhere: written.anywhere || returned.anywhere });
        self.summaries.insert(function, summary.clone());
        summary
    }

    /// The variables the loop of `members` may write.
    pub(super) fn written_in(&mut self, members: &AHashSet<BlockId>, memory: &Memory) -> AHashSet<ValueId> {
        let module = self.module;
        let ops: Vec<OpId> = members.iter().flat_map(|&b| module.block_ops(b)).flat_map(|op| std::iter::once(op).chain(ops_under(module, op))).collect();
        // what the loop itself computes: what is known of it may be left from an earlier run of the same code
        let mut inside: AHashSet<ValueId> = members.iter().flat_map(|&b| module.block(b).args.iter().copied()).collect();
        inside.extend(ops.iter().flat_map(|&op| module.op(op).results.iter().map(|&(r, _)| r)));
        let known = |run: &Self, v: ValueId| {
            if inside.contains(&v) {
                return None;
            }
            Some(match run.env.get(&v) {
                Some(Term::Place(slot, _) | Term::Within(slot, _)) => vec![*slot],
                _ => Vec::new(),
            })
        };
        let mut written = Targets::default();
        let mut seen = AHashSet::new();
        for &op in &ops {
            let (targets, anywhere) = self.targets(op);
            written.anywhere |= anywhere;
            for target in targets {
                self.trace(target, &known, &mut seen, &mut written);
            }
        }
        if written.anywhere {
            written.values.extend(memory.keys().copied());
        }
        written.values
    }

    /// The bytes behind the parameter `index` of `function`, where it is a variable: one lent to write (`inout`), or to read.
    pub(super) fn behind(&self, function: OpId, index: usize) -> Option<u64> {
        let Some(AttrValue::List(params, _)) = attr(self.module, self.ctx, function, "arg_attrs") else { return None };
        let Some(AttrValue::Dict(entries, _)) = params.get(index) else { return None };
        let find = |key: &str| entries.iter().find(|(k, _)| self.module.get_string(*k) == key).and_then(|(_, v)| self.ctx.get_attr(*v));
        if !exclusive(self.module, self.ctx, function, index) && find("borrow").is_none() {
            return None;
        }
        find("dereferenceable").and_then(|v| self.integer(v)).and_then(|n| u64::try_from(n).ok())
    }

    /// `index` widened or cut to the width of an address; it is signed.
    fn address(&mut self, index: &Term) -> Option<String> {
        let to = self.module.target.pointer_width();
        match index {
            Term::Bits(t, w) if *w == to => Some(t.clone()),
            Term::Bits(t, w) if *w < to => Some(self.define(&format!("(_ BitVec {to})"), format!("((_ sign_extend {}) {t})", to - w))),
            _ => None,
        }
    }

    /// Whether `bytes` past `base` is still in the same variable.
    fn inside(&self, base: &Term, bytes: u64) -> bool {
        matches!(base, Term::Place(slot, offset) if self.extent(*slot).is_some_and(|extent| offset + bytes < extent))
    }

    pub(super) fn gep(&mut self, op: OpId, operands: &[Term], reach: &str) -> Result<Term, Failure> {
        let refused = || "an address computed this way";
        let Some(AttrValue::Type(elem, _)) = attr(self.module, self.ctx, op, "elem_type") else { return Err(self.unsupported(refused())) };
        let elem = *elem;
        let raw = attr(self.module, self.ctx, op, "rawConstantIndices").and_then(|a| raw_indices(self.ctx, self.module, a));
        let (Some(raw), Some(stride), Some(base)) = (raw, self.size(elem), operands.first()) else { return Err(self.unsupported(refused())) };
        // bytes written out, or one element index computed at run time
        let (bytes, index) = match raw.as_slice() {
            [None] if operands.len() == 2 => {
                let Some(index) = self.address(&operands[1]) else { return Err(self.unsupported(refused())) };
                // a number written out is a field like any other
                match literal_value(&index).and_then(|n| n.checked_mul(stride)) {
                    Some(bytes) if self.inside(base, bytes) => (Some(bytes), String::new()),
                    _ => (None, index),
                }
            }
            constants => {
                let constants: Option<Vec<i64>> = constants.iter().copied().collect();
                let bytes = constants.and_then(|c| gep_offset(self.ctx, self.module, elem, &c).ok()).and_then(|n| u64::try_from(n).ok());
                let Some(bytes) = bytes else { return Err(self.unsupported(refused())) };
                (Some(bytes), String::new())
            }
        };
        match base.clone() {
            Term::Place(slot, offset) => {
                let extent = self.extent(slot).unwrap_or(0);
                match bytes {
                    Some(bytes) if offset + bytes <= extent => Ok(Term::Place(slot, offset + bytes)),
                    None if stride > 0 && offset <= extent => {
                        let room = self.literal((extent - offset) / stride);
                        self.prove(reach, &format!("(bvult {index} {room})"), "that the index is inside the variable")?;
                        Ok(Term::Within(slot, stride))
                    }
                    _ => Err(self.unsupported("an address outside its variable")),
                }
            }
            Term::Data { len, at, stride: element } => {
                let index = match bytes {
                    None if stride == element => index,
                    Some(bytes) if element > 0 && bytes % element == 0 => self.literal(bytes / element),
                    // (a field of one element)
                    Some(bytes) if bytes < element => {
                        self.prove(reach, &format!("(bvult {at} {len})"), "that the address is inside the slice")?;
                        return Ok(Term::Inside(element - bytes));
                    }
                    _ => return Err(self.unsupported(refused())),
                };
                self.prove(reach, &format!("(bvule {index} (bvsub {len} {at}))"), "that the address is inside the slice")?;
                let width = self.module.target.pointer_width();
                let at = self.define(&format!("(_ BitVec {width})"), format!("(bvadd {at} {index})"));
                Ok(Term::Data { len, at, stride: element })
            }
            Term::Within(slot, room) if bytes.is_some_and(|b| b <= room) => Ok(Term::Within(slot, room - bytes.unwrap_or(0))),
            Term::Inside(room) if bytes.is_some_and(|b| b <= room) => Ok(Term::Inside(room - bytes.unwrap_or(0))),
            _ => Err(self.unsupported("an address computed from a pointer it does not follow")),
        }
    }

    pub(super) fn load(&mut self, address: &Term, result: ValueId, reach: &str, memory: &mut Memory) -> Result<Term, Failure> {
        let ty = self.module.value(result).ty;
        let size = self.size(ty).ok_or_else(|| self.unsupported("a load of a value of no known size"))?;
        match address.clone() {
            Term::Place(slot, offset) if self.extent(slot).is_some_and(|extent| offset + size <= extent) => Ok(self.read(memory, Cell { slot, offset, ty })),
            Term::Within(_, room) | Term::Inside(room) if size <= room => Ok(self.arbitrary_of(ty)),
            Term::Data { len, at, stride } if size <= stride => {
                self.prove(reach, &format!("(bvult {at} {len})"), "that the address is inside the slice")?;
                Ok(self.arbitrary_of(ty))
            }
            _ => Err(self.unsupported("a load from an address it does not follow")),
        }
    }

    pub(super) fn store(&mut self, value: &Term, ty: TypeId, address: &Term, reach: &str, memory: &mut Memory) -> Result<(), Failure> {
        // an address kept in memory could be written through unseen
        if value.is_address() {
            return Err(self.unsupported("a reference kept in a variable"));
        }
        let size = self.size(ty).ok_or_else(|| self.unsupported("a store of a value of no known size"))?;
        match address.clone() {
            Term::Place(slot, offset) if self.extent(slot).is_some_and(|extent| offset + size <= extent) => {
                self.write(memory, Cell { slot, offset, ty }, value.clone());
            }
            Term::Within(slot, room) if size <= room => self.forget(slot, memory),
            Term::Inside(room) if size <= room => {}
            Term::Data { len, at, stride } if size <= stride => {
                self.prove(reach, &format!("(bvult {at} {len})"), "that the address is inside the slice")?;
            }
            _ => return Err(self.unsupported("a store to an address it does not follow")),
        }
        Ok(())
    }

    /// `memref.load` and `memref.store` with an index: it is below the length.
    pub(super) fn element(&mut self, view: &Term, index: &Term, reach: &str) -> Result<(), Failure> {
        let (Term::View { len, .. }, Some(index)) = (view, self.address(index)) else {
            return Err(self.unsupported("an element of what it does not follow"));
        };
        self.prove(reach, &format!("(bvult {index} {len})"), "that the index is inside the slice")
    }

    /// `memref.from_ptr`: a slice of `count` elements at `address`.
    pub(super) fn view(&mut self, address: &Term, count: &Term, result: ValueId, reach: &str) -> Result<Term, Failure> {
        let Some((_, stride)) = self.sequence(self.module.value(result).ty) else { return Err(self.unsupported("a `memref` of this shape")) };
        let Some(len) = self.address(count) else { return Err(self.unsupported("a slice of a length it does not follow")) };
        match address.clone() {
            Term::Data { len: whole, at, stride: element } if element == stride => {
                self.prove(reach, &format!("(bvule {len} (bvsub {whole} {at}))"), "that the slice is inside the one it is cut from")?;
            }
            // (written through from here on without being seen: nothing is known of it any more)
            Term::Place(slot, offset) if stride > 0 && self.extent(slot).is_some_and(|extent| offset <= extent) => {
                let room = self.literal((self.extent(slot).unwrap_or(0) - offset) / stride);
                self.prove(reach, &format!("(bvule {len} {room})"), "that the slice is inside the variable")?;
                self.escaped.insert(slot);
            }
            // (a raw pointer: what it was made from is the code's to get right)
            Term::Opaque => {}
            _ => return Err(self.unsupported("a slice made from this address")),
        }
        Ok(Term::View { len, stride })
    }

    /// The position of the field `op` names in `ty`.
    pub(super) fn position(&self, op: OpId, ty: TypeId) -> Option<usize> {
        let name = self.text(op, "field")?;
        match self.ctx.get_type(ty.base())? {
            Type::Struct { fields, .. } => fields.iter().position(|f| self.module.get_string(f.name) == name),
            _ => name.parse().ok(),
        }
    }
}

/// The number a term writes out (`(_ bv7 64)`).
fn literal_value(term: &str) -> Option<u64> {
    term.strip_prefix("(_ bv")?.split(' ').next()?.parse().ok()
}
