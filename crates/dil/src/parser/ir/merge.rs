//! Joining modules converted side by side.
//!
//! Top-level items convert independently, so each thread converts its share into a copy of the
//! module as it was before any item ([`Module::fork`]). The copies are then joined into one
//! module that is the module a single thread would have built, id for id:
//!
//! 1. each copy hands over what it added ([`Module::into_fragment`]): the ops, regions, blocks,
//!    values, asm operand lists and spans it created, plus the pre-existing ops it rewrote
//!    (a placeholder made ahead of time keeps its id);
//! 2. every id in a fragment is moved to where it will land ([`Fragment::remap`]), which needs
//!    only the counts of the fragments before it, so fragments do this in parallel;
//! 3. the fragments are appended in item order (`Module::absorb`).
//!
//! Ids below a domain's mark exist before the fork and mean the same in every copy; ids at or
//! above it are the copy's own and shift.

use dark_lang_adt::arena::{Arena, ArenaKey};
use dark_lang_common::{
    index::Index,
    value_store::{StringLiteralId, ValueStore},
};

use super::{
    dialect::ids::DialectPayload,
    ids::{BlockId, OpId, RegionId, ValueId},
    loc::{TokenSpan, TokenSpanIndex},
    module::Module,
    op::{Block, Op, Region},
    operands::AsmOperand,
    symbols::{SymbolDef, SymbolUse},
    value::{Value, ValueDef},
};

/// How many of each arena a module holds: the point a fork starts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Marks {
    pub ops: u32,
    pub regions: u32,
    pub blocks: u32,
    pub values: u32,
    pub asm: u32,
    pub spans: u32,
}

impl Marks {
    /// The marks with the four arenas rounded up to a segment boundary: where the first slot of
    /// a run made after `Module::align_segments` lands. Spans and asm operand lists are not in
    /// segments.
    pub fn aligned(self) -> Marks {
        let up = |n: u32| {
            let seg = Arena::<u8>::SEGMENT_SLOTS as u32;
            n.div_ceil(seg) * seg
        };
        Marks {
            ops: up(self.ops),
            regions: up(self.regions),
            blocks: up(self.blocks),
            values: up(self.values),
            ..self
        }
    }
}

/// One id domain: ids below `mark` stay, the rest move to start at `base`.
#[derive(Debug, Clone, Copy)]
struct Domain {
    mark: u32,
    base: u32,
}

impl Domain {
    fn map(self, index: u32) -> u32 {
        if index < self.mark {
            index
        } else {
            self.base + (index - self.mark)
        }
    }
}

/// Where each domain's ids go.
#[derive(Debug, Clone, Copy)]
pub struct Remap {
    ops: Domain,
    regions: Domain,
    blocks: Domain,
    values: Domain,
    asm: Domain,
    spans: Domain,
}

impl Remap {
    /// For a fragment forked at `mark` whose items land after `at` (the module with everything
    /// before it already joined).
    pub fn new(mark: Marks, at: Marks) -> Self {
        let d = |mark, base| Domain { mark, base };
        Remap {
            ops: d(mark.ops, at.ops),
            regions: d(mark.regions, at.regions),
            blocks: d(mark.blocks, at.blocks),
            values: d(mark.values, at.values),
            asm: d(mark.asm, at.asm),
            spans: d(mark.spans, at.spans),
        }
    }

    /// Where the moved ids start.
    pub fn base(&self) -> Marks {
        Marks {
            ops: self.ops.base,
            regions: self.regions.base,
            blocks: self.blocks.base,
            values: self.values.base,
            asm: self.asm.base,
            spans: self.spans.base,
        }
    }

    pub fn op(&self, id: OpId) -> OpId {
        if id.is_valid() {
            OpId::new(self.ops.map(id.index()), 0)
        } else {
            id
        }
    }

    pub fn region(&self, id: RegionId) -> RegionId {
        if id.is_valid() {
            RegionId::new(self.regions.map(id.index()), 0)
        } else {
            id
        }
    }

    pub fn block(&self, id: BlockId) -> BlockId {
        if id.is_valid() {
            BlockId::new(self.blocks.map(id.index()), 0)
        } else {
            id
        }
    }

    pub fn value(&self, id: ValueId) -> ValueId {
        if id.is_valid() {
            ValueId::new(self.values.map(id.index()), 0)
        } else {
            id
        }
    }

    fn span(&self, id: TokenSpanIndex) -> TokenSpanIndex {
        if id.is_valid() {
            TokenSpanIndex::new(self.spans.map(id.value() as u32) as i32)
        } else {
            id
        }
    }

    fn uses(&self, uses: &mut [super::op::Use]) {
        for u in uses {
            u.value = self.value(u.value);
            u.span = self.span(u.span);
        }
    }

    fn op_fields(&self, op: &mut Op, is_asm: bool) {
        op.name_span = self.span(op.name_span);
        self.uses(&mut op.operands);
        for (v, s) in &mut op.results {
            *v = self.value(*v);
            *s = self.span(*s);
        }
        for succ in &mut op.successors {
            succ.block = self.block(succ.block);
            succ.span = self.span(succ.span);
            self.uses(&mut succ.args);
        }
        for r in &mut op.regions {
            *r = self.region(*r);
        }
        op.parent = self.block(op.parent);
        op.prev = self.op(op.prev);
        op.next = self.op(op.next);
        if is_asm && op.payload.is_valid() {
            let (id, extra) = op.payload.to_u32s();
            op.payload = DialectPayload::from_u32s(self.asm.map(id), extra);
        }
    }

    pub fn symbol_def(&self, d: &mut SymbolDef) {
        d.block = self.block(d.block);
        d.op = self.op(d.op);
    }

    pub fn symbol_use(&self, u: &mut SymbolUse) {
        u.block = self.block(u.block);
    }
}

/// What a forked module added, to be joined into the module it was forked from.
pub struct Fragment {
    mark: Marks,
    ops: Vec<Op>,
    regions: Vec<Region>,
    blocks: Vec<Block>,
    values: Vec<Value>,
    asm: Vec<Box<[AsmOperand]>>,
    spans: Vec<TokenSpan>,
    /// Ops that existed before the fork and were rewritten in it.
    rewritten: Vec<(OpId, Op)>,
    /// The ops each container block (the module block, the body of a module that was set up
    /// ahead of conversion) got, in order.
    containers: Vec<(BlockId, Vec<OpId>)>,
    asm_name: Vec<StringLiteralId>,
    /// Set by `remap`: the marks the fragment was moved to start at.
    base: Marks,
}

impl Fragment {
    pub fn counts(&self) -> Marks {
        Marks {
            ops: self.ops.len() as u32,
            regions: self.regions.len() as u32,
            blocks: self.blocks.len() as u32,
            values: self.values.len() as u32,
            asm: self.asm.len() as u32,
            spans: self.spans.len() as u32,
        }
    }

    /// Moves every id to where it lands. Touches only the fragment, so fragments can do this at
    /// the same time.
    pub fn remap(&mut self, r: &Remap) {
        self.base = r.base();
        let is_asm = |op: &Op, names: &[StringLiteralId]| names.contains(&op.name);
        for op in &mut self.ops {
            let asm = is_asm(op, &self.asm_name);
            r.op_fields(op, asm);
        }
        for (_, op) in &mut self.rewritten {
            let asm = is_asm(op, &self.asm_name);
            r.op_fields(op, asm);
        }
        for id in &mut self.rewritten {
            id.0 = r.op(id.0);
        }
        for reg in &mut self.regions {
            for b in &mut reg.blocks {
                *b = r.block(*b);
            }
            reg.parent = r.op(reg.parent);
            reg.ret_span = r.span(reg.ret_span);
            for p in &mut reg.params {
                p.value = r.value(p.value);
                p.value_span = r.span(p.value_span);
                p.ty_span = r.span(p.ty_span);
            }
        }
        for b in &mut self.blocks {
            b.label_span = r.span(b.label_span);
            for a in &mut b.args {
                *a = r.value(*a);
            }
            b.head = r.op(b.head);
            b.tail = r.op(b.tail);
            for p in &mut b.preds {
                *p = r.block(*p);
            }
            b.parent = r.region(b.parent);
        }
        for v in &mut self.values {
            v.ty_span = r.span(v.ty_span);
            v.name_span = r.span(v.name_span);
            v.def = match v.def {
                ValueDef::BlockArg { block, index } => ValueDef::BlockArg {
                    block: r.block(block),
                    index,
                },
                ValueDef::OpResult { op } => ValueDef::OpResult { op: r.op(op) },
                other => other,
            };
        }
        for (block, ops) in &mut self.containers {
            *block = r.block(*block);
            for op in ops {
                *op = r.op(*op);
            }
        }
    }
}

impl Module {
    pub fn marks(&self) -> Marks {
        Marks {
            ops: self.ops.slots() as u32,
            regions: self.regions.slots() as u32,
            blocks: self.blocks.slots() as u32,
            values: self.values.slots() as u32,
            asm: self.asm_operands.len() as u32,
            spans: self.spans.len() as u32,
        }
    }

    /// A module that starts as this one is now (same ops, regions, blocks and values, so their
    /// ids mean the same), and shares its source and dialects.
    pub fn fork(&self) -> Module {
        Module {
            buf: self.buf.clone(),
            loc_reg: self.loc_reg.clone(),
            ops: self.ops.clone(),
            regions: self.regions.clone(),
            blocks: self.blocks.clone(),
            values: self.values.clone(),
            funcs: Arena::new(),
            asm_operands: self.asm_operands.clone(),
            locations: std::sync::Arc::new(ValueStore::new()),
            capture_tables: std::sync::Arc::new(ValueStore::new()),
            spans: std::sync::Arc::new((*self.spans).clone()),
            root: self.root,
            target: self.target.clone(),
            symbols: Default::default(),
            externs: self.externs.clone(),
            instances: self.instances.clone(),
            keys: self.keys,
            shard_hints: None,
            ownership_checked: self.ownership_checked,
            check_elim: self.check_elim,
            unproven: self.unproven,
        }
    }

    /// What this module (forked at `mark`) added, with `rewritten` the pre-existing ops it
    /// filled in. `None` if it holds something that cannot be moved (locations, functions) or
    /// had ops removed.
    pub fn into_fragment(
        mut self,
        mark: Marks,
        rewritten: &[OpId],
        containers: &[BlockId],
    ) -> Option<Fragment> {
        if self.locations.len() != 0 || self.capture_tables.len() != 0 || self.funcs.len() != 0 {
            return None;
        }
        let containers: Vec<(BlockId, Vec<OpId>)> = containers
            .iter()
            .map(|&b| (b, self.block_ops(b).collect()))
            .collect();
        let rewritten = rewritten
            .iter()
            .map(|&id| self.ops.get(id).cloned().map(|op| (id, op)))
            .collect::<Option<Vec<_>>>()?;
        let asm_name = [
            "asm.inst",
            "asm.label",
            "asm.directive",
            "asm.raw",
            "asm.block",
        ]
        .iter()
        .map(|n| self.intern_string(n))
        .collect();
        Some(Fragment {
            mark,
            ops: self.ops.take_tail(mark.ops as usize)?,
            regions: self.regions.take_tail(mark.regions as usize)?,
            blocks: self.blocks.take_tail(mark.blocks as usize)?,
            values: self.values.take_tail(mark.values as usize)?,
            asm: self.asm_operands.split_off(mark.asm as usize),
            spans: self.spans.as_slice()[mark.spans as usize..].to_vec(),
            rewritten,
            containers,
            asm_name,
            base: mark,
        })
    }

    /// Appends remapped fragments, in order: their arenas go on the end (filled in by several
    /// threads when there is a lot), the ops they filled in replace their placeholders, and the
    /// ops they put in each container block join that block's list.
    pub fn absorb_all(&mut self, frags: Vec<Fragment>) {
        let (mut ops, mut regions, mut blocks, mut values) = (vec![], vec![], vec![], vec![]);
        let mut rest = Vec::with_capacity(frags.len());
        for f in frags {
            ops.push(f.ops);
            regions.push(f.regions);
            blocks.push(f.blocks);
            values.push(f.values);
            rest.push((f.asm, f.spans, f.rewritten, f.containers));
        }
        // each fragment starts on a segment boundary, so that a fragment can be lent whole
        self.ops.extend_aligned_par(ops);
        self.regions.extend_aligned_par(regions);
        self.blocks.extend_aligned_par(blocks);
        self.values.extend_aligned_par(values);
        for (asm, spans, rewritten, containers) in rest {
            self.asm_operands.extend(asm);
            std::sync::Arc::get_mut(&mut self.spans)
                .expect("spans are not shared while fragments are joined")
                .extend(spans);
            for (id, op) in rewritten {
                self.ops[id] = op;
            }
            for (block, ops) in containers {
                for op in ops {
                    self.append_op(block, op);
                }
            }
        }
    }
}

impl Fragment {
    /// The ops this fragment put in `block`, in order (ids as they land, once remapped).
    pub fn ops_in(&self, block: BlockId) -> Vec<OpId> {
        self.containers
            .iter()
            .filter(|(b, _)| *b == block)
            .flat_map(|(_, ops)| ops.iter().copied())
            .collect()
    }

    pub fn mark(&self) -> Marks {
        self.mark
    }

    /// Where this fragment's own ops start in the joined module (set by [`Self::remap`]).
    pub fn expected_base(&self) -> Marks {
        self.base
    }
}
